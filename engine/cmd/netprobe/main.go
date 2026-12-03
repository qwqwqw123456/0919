// netprobe：Agent 的高并发网络执行器。
//
// 为什么单独用 Go 写：扫描/探测的瓶颈是海量短连接和连接复用，Python 在这块
// 受 GIL 和每请求建连拖累。这里的定位是「纯执行器」——只做机械动作，不做判断，
// 决策留在 Python 编排层。输入输出都是 JSON，一次进程只做一件事。
//
// 用法：netprobe < scan.json，结果 < stdout。
package main

import (
	"context"
	"crypto/sha1"
	"crypto/tls"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type request struct {
	Action      string   `json:"action"`
	Targets     []string `json:"targets"`
	Ports       string   `json:"ports"`
	URLs        []string `json:"urls"`
	Method      string   `json:"method"`
	Concurrency int      `json:"concurrency"`
	TimeoutMS   int      `json:"timeout_ms"`
	IGNORETLS   bool     `json:"ignore_tls"`
	MaxBytes    int      `json:"max_bytes"`
	Base        string   `json:"base"`
	Paths       []string `json:"paths"`
}

type hit struct {
	Host     string `json:"host"`
	Port     int    `json:"port,omitempty"`
	URL      string `json:"url,omitempty"`
	Status   int    `json:"status,omitempty"`
	FinalURL string `json:"final_url,omitempty"`
	Title    string `json:"title,omitempty"`
	Server   string `json:"server,omitempty"`
	Bytes    int    `json:"bytes,omitempty"`
	RTTMS    int64  `json:"rtt_ms"`
	FP       string `json:"fp,omitempty"`
	Error    string `json:"error,omitempty"`
}

type response struct {
	OK        bool   `json:"ok"`
	Kind      string `json:"kind"`
	ElapsedMS int64  `json:"elapsed_ms"`
	Requested int    `json:"requested"`
	Count     int    `json:"count"`
	Results   []hit  `json:"results"`
	Error     string `json:"error,omitempty"`
}

// 硬上限：执行器不接受无界任务，量级越界直接拒绝，由编排层自己缩小范围。
const (
	maxHosts     = 1024
	maxPorts     = 4096
	maxURLs      = 256
	maxConc      = 1024
	maxTimeoutMS = 30000
	defaultMB    = 262144
)

var titleRe = regexp.MustCompile(`(?is)<title[^>]*>(.*?)</title>`)

func main() {
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		fail("读取输入失败: " + err.Error())
	}
	var req request
	if err := json.Unmarshal(raw, &req); err != nil {
		fail("输入不是合法 JSON: " + err.Error())
	}
	if req.Concurrency <= 0 {
		req.Concurrency = 128
	}
	if req.Concurrency > maxConc {
		fail(fmt.Sprintf("concurrency 上限 %d", maxConc))
	}
	if req.TimeoutMS <= 0 {
		req.TimeoutMS = 800
	}
	if req.TimeoutMS > maxTimeoutMS {
		fail(fmt.Sprintf("timeout_ms 上限 %d", maxTimeoutMS))
	}
	if req.MaxBytes <= 0 {
		req.MaxBytes = defaultMB
	}
	started := time.Now()
	var resp response
	resp.Kind = req.Action
	switch req.Action {
	case "scan":
		resp = runScan(req)
	case "probe":
		resp = runProbe(req)
	case "enum":
		resp = runEnum(req)
	default:
		fail("action 只支持 scan / probe")
	}
	resp.ElapsedMS = time.Since(started).Milliseconds()
	if resp.Kind == "" {
		resp.Kind = req.Action
	}
	out, _ := json.Marshal(resp)
	fmt.Println(string(out))
	if !resp.OK {
		os.Exit(1)
	}
}

func fail(msg string) {
	out, _ := json.Marshal(response{OK: false, Kind: "error", Error: msg})
	fmt.Println(string(out))
	os.Exit(2)
}

func runScan(req request) response {
	ports, err := parsePorts(req.Ports)
	if err != nil {
		return response{Kind: "scan", Error: err.Error()}
	}
	if len(ports) > maxPorts {
		return response{Kind: "scan", Error: fmt.Sprintf("端口数 %d 超过上限 %d", len(ports), maxPorts)}
	}
	hosts, err := expandTargets(req.Targets)
	if err != nil {
		return response{Kind: "scan", Error: err.Error()}
	}
	total := len(hosts) * len(ports)
	if total > 300000 {
		return response{Kind: "scan", Error: fmt.Sprintf("探测点 %d 过多，先按子网/端口段拆小", total)}
	}
	resp := response{Kind: "scan", Requested: total, Results: []hit{}}
	dialer := &net.Dialer{Timeout: time.Duration(req.TimeoutMS) * time.Millisecond}
	sem := make(chan struct{}, req.Concurrency)
	var wg sync.WaitGroup
	var mu sync.Mutex
	for _, host := range hosts {
		for _, port := range ports {
			wg.Add(1)
			sem <- struct{}{}
			go func(h string, p int) {
				defer wg.Done()
				defer func() { <-sem }()
				t0 := time.Now()
				conn, err := dialer.DialContext(context.Background(), "tcp", net.JoinHostPort(h, strconv.Itoa(p)))
				rtt := time.Since(t0).Milliseconds()
				if err != nil {
					return
				}
				_ = conn.Close()
				mu.Lock()
				resp.Results = append(resp.Results, hit{Host: h, Port: p, RTTMS: rtt})
				mu.Unlock()
			}(host, port)
		}
	}
	wg.Wait()
	resp.OK = true
	resp.Count = len(resp.Results)
	return resp
}

func makeClient(req request) (*http.Client, *http.Transport) {
	transport := &http.Transport{
		MaxIdleConns:        req.Concurrency * 2,
		MaxIdleConnsPerHost: 16,
		MaxConnsPerHost:     req.Concurrency,
		IdleConnTimeout:     30 * time.Second,
		DialContext: (&net.Dialer{
			Timeout:   time.Duration(req.TimeoutMS) * time.Millisecond,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		TLSHandshakeTimeout: time.Duration(req.TimeoutMS) * time.Millisecond,
		TLSClientConfig:     &tls.Config{InsecureSkipVerify: req.IGNORETLS},
	}
	return &http.Client{
		Transport: transport,
		Timeout:   time.Duration(req.TimeoutMS) * time.Millisecond,
		CheckRedirect: func(r *http.Request, via []*http.Request) error {
			if len(via) >= 5 {
				return http.ErrUseLastResponse
			}
			return nil
		},
	}, transport
}

func runProbe(req request) response {
	if len(req.URLs) == 0 {
		return response{Kind: "probe", Error: "urls 不能为空"}
	}
	if len(req.URLs) > maxURLs {
		return response{Kind: "probe", Error: fmt.Sprintf("urls 超过上限 %d", maxURLs)}
	}
	method := strings.ToUpper(strings.TrimSpace(req.Method))
	if method == "" {
		method = "GET"
	}
	if method != "GET" && method != "HEAD" {
		return response{Kind: "probe", Error: "method 只支持 GET / HEAD"}
	}
	client, transport := makeClient(req)
	defer transport.CloseIdleConnections()
	resp := response{Kind: "probe", Requested: len(req.URLs), Results: []hit{}}
	sem := make(chan struct{}, req.Concurrency)
	var wg sync.WaitGroup
	var mu sync.Mutex
	for _, u := range req.URLs {
		wg.Add(1)
		sem <- struct{}{}
		go func(url string) {
			defer wg.Done()
			defer func() { <-sem }()
			t0 := time.Now()
			hr := hit{URL: url}
			r, err := http.NewRequest(method, url, nil)
			if err != nil {
				hr.Error = err.Error()
				mu.Lock()
				resp.Results = append(resp.Results, hr)
				mu.Unlock()
				return
			}
			r.Header.Set("User-Agent", "Mozilla/5.0 (compatible; doubao-agent-netprobe/1.0)")
			res, err := client.Do(r)
			hr.RTTMS = time.Since(t0).Milliseconds()
			if err != nil {
				hr.Error = shortErr(err)
				mu.Lock()
				resp.Results = append(resp.Results, hr)
				mu.Unlock()
				return
			}
			defer res.Body.Close()
			hr.Status = res.StatusCode
			hr.FinalURL = res.Request.URL.String()
			hr.Server = res.Header.Get("Server")
			body, _ := io.ReadAll(io.LimitReader(res.Body, int64(req.MaxBytes)))
			hr.Bytes = len(body)
			hr.FP = fmt.Sprintf("%x", sha1.Sum(body))[:12]
			if m := titleRe.FindSubmatch(body); len(m) > 1 {
				hr.Title = strings.TrimSpace(string(m[1]))
				if len(hr.Title) > 120 {
					hr.Title = hr.Title[:120]
				}
			}
			mu.Lock()
			resp.Results = append(resp.Results, hr)
			mu.Unlock()
		}(u)
	}
	wg.Wait()
	resp.OK = true
	resp.Count = len(resp.Results)
	return resp
}

func runEnum(req request) response {
	if strings.TrimSpace(req.Base) == "" {
		return response{Kind: "enum", Error: "base 不能为空"}
	}
	if len(req.Paths) == 0 {
		return response{Kind: "enum", Error: "paths 不能为空"}
	}
	if len(req.Paths) > maxURLs {
		return response{Kind: "enum", Error: fmt.Sprintf("paths 超过上限 %d", maxURLs)}
	}
	base := strings.TrimRight(req.Base, "/")
	client, transport := makeClient(req)
	// 枚举必须看到 301/302 本身，跟过去就只剩软 404 了
	client.CheckRedirect = func(r *http.Request, via []*http.Request) error {
		return http.ErrUseLastResponse
	}
	defer transport.CloseIdleConnections()

	resp := response{Kind: "enum", Requested: len(req.Paths), Results: []hit{}}
	sem := make(chan struct{}, req.Concurrency)
	var wg sync.WaitGroup
	var mu sync.Mutex
	for _, raw := range req.Paths {
		path := raw
		if !strings.HasPrefix(path, "/") {
			path = "/" + path
		}
		full := base + path
		wg.Add(1)
		sem <- struct{}{}
		go func(u string) {
			defer wg.Done()
			defer func() { <-sem }()
			t0 := time.Now()
			hr := hit{URL: u}
			r, err := http.NewRequest("GET", u, nil)
			if err != nil {
				hr.Error = err.Error()
				mu.Lock()
				resp.Results = append(resp.Results, hr)
				mu.Unlock()
				return
			}
			r.Header.Set("User-Agent", "Mozilla/5.0 (compatible; doubao-agent-netprobe/1.0)")
			res, err := client.Do(r)
			hr.RTTMS = time.Since(t0).Milliseconds()
			if err != nil {
				hr.Error = shortErr(err)
				mu.Lock()
				resp.Results = append(resp.Results, hr)
				mu.Unlock()
				return
			}
			defer res.Body.Close()
			hr.Status = res.StatusCode
			hr.FinalURL = res.Request.URL.String()
			hr.Server = res.Header.Get("Server")
			if loc := res.Header.Get("Location"); loc != "" {
				hr.Title = loc // 复用字段：枚举里记录跳转目标
			}
			body, _ := io.ReadAll(io.LimitReader(res.Body, int64(req.MaxBytes)))
			hr.Bytes = len(body)
			hr.FP = fmt.Sprintf("%x", sha1.Sum(body))[:12]
			mu.Lock()
			resp.Results = append(resp.Results, hr)
			mu.Unlock()
		}(full)
	}
	wg.Wait()
	resp.OK = true
	resp.Count = len(resp.Results)
	return resp
}

func shortErr(err error) string {
	msg := err.Error()
	if len(msg) > 160 {
		msg = msg[:160]
	}
	return msg
}

func parsePorts(spec string) ([]int, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil, fmt.Errorf("ports 不能为空")
	}
	seen := map[int]bool{}
	var out []int
	for _, part := range strings.Split(spec, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if strings.Contains(part, "-") {
			ab := strings.SplitN(part, "-", 2)
			lo, err1 := strconv.Atoi(strings.TrimSpace(ab[0]))
			hi, err2 := strconv.Atoi(strings.TrimSpace(ab[1]))
			if err1 != nil || err2 != nil || lo > hi {
				return nil, fmt.Errorf("端口段 %q 不合法", part)
			}
			if lo < 1 || hi > 65535 {
				return nil, fmt.Errorf("端口段 %q 越界（1-65535）", part)
			}
			for p := lo; p <= hi; p++ {
				if !seen[p] {
					seen[p] = true
					out = append(out, p)
				}
			}
			continue
		}
		p, err := strconv.Atoi(part)
		if err != nil || p < 1 || p > 65535 {
			return nil, fmt.Errorf("端口 %q 不合法", part)
		}
		if !seen[p] {
			seen[p] = true
			out = append(out, p)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("没有解析出端口")
	}
	return out, nil
}

func expandTargets(targets []string) ([]string, error) {
	if len(targets) == 0 {
		return nil, fmt.Errorf("targets 不能为空")
	}
	var out []string
	for _, item := range targets {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		if strings.Contains(item, "/") {
			ip, ipnet, err := net.ParseCIDR(item)
			if err != nil {
				return nil, fmt.Errorf("CIDR %q 不合法", item)
			}
			base := ip.Mask(ipnet.Mask)
			for cur := base; ipnet.Contains(cur); incIP(cur) {
				out = append(out, cur.String())
				if len(out) > maxHosts {
					return nil, fmt.Errorf("主机数超过上限 %d", maxHosts)
				}
			}
			// /32 由 Contains 覆盖；/31 会自然覆盖两端
			continue
		}
		if net.ParseIP(item) == nil {
			// 允许写域名，交给 Dial 解析
			if strings.ContainsAny(item, " \t") {
				return nil, fmt.Errorf("目标 %q 含空白", item)
			}
		}
		out = append(out, item)
		if len(out) > maxHosts {
			return nil, fmt.Errorf("主机数超过上限 %d", maxHosts)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("没有解析出目标")
	}
	return out, nil
}

func incIP(ip net.IP) {
	for i := len(ip) - 1; i >= 0; i-- {
		ip[i]++
		if ip[i] != 0 {
			return
		}
	}
}

var _ = atomic.AddInt64
