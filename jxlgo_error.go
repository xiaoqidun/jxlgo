// Copyright 2026-2027 肖其顿 (XIAO QI DUN)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package jxlgo

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/bits"
)

// ErrInvalid 表示码流、容器或参数不符合规范
var ErrInvalid = errors.New("invalid jxl data")

// ErrUnsupported 表示当前操作不支持的特性
var ErrUnsupported = errors.New("unsupported jxl feature")

// ErrLimit 表示输入、像素或工作内存超出用户配置的上限
var ErrLimit = errors.New("jxl resource limit exceeded")

// ErrClosed 表示解码器、流式编码器或帧迭代器已关闭
var ErrClosed = errors.New("jxl stream is closed")

// FormatError 表示码流、容器或参数格式错误
type FormatError struct {
	Op     string
	Detail string
	err    error
}

// UnsupportedError 表示不支持的格式特性或处理能力
type UnsupportedError struct {
	Op     string
	Detail string
}

// LimitError 表示输入、输出、像素或工作内存超出上限
type LimitError struct {
	Resource string
	Limit    uint64
	Required uint64
	Detail   string
}

// DefaultLimits 返回默认安全资源上限配置（256MiB输入、Level5上限268M像素、512MiB工作内存）
// 返回: Limits 默认资源上限结构体
func DefaultLimits() Limits {
	return Limits{
		MaxInputBytes:  256 << 20,
		MaxPixels:      1 << 28,
		MaxMemoryBytes: 512 << 20,
	}
}

// formatErr 构造带操作名与详情的FormatError
// 入参: op 发生错误的操作名, detail 具体格式错误说明
// 返回: error 格式错误实例
func formatErr(op, detail string) error {
	return &FormatError{Op: op, Detail: detail}
}

// wrapFormatErr 构造包装底层原因错误的FormatError
// 入参: op 发生错误的操作名, detail 具体格式错误说明, err 底层原因错误
// 返回: error 格式错误实例
func wrapFormatErr(op, detail string, err error) error {
	if err == nil {
		return formatErr(op, detail)
	}
	if detail == "" {
		detail = err.Error()
	} else {
		detail = detail + ": " + err.Error()
	}
	return &FormatError{Op: op, Detail: detail, err: err}
}

// formatErrf 按格式化模板构造FormatError
// 入参: op 发生错误的操作名, format 格式化模板, args 格式化参数
// 返回: error 格式错误实例
func formatErrf(op, format string, args ...any) error {
	return &FormatError{Op: op, Detail: fmt.Sprintf(format, args...)}
}

// unsupportedErr 构造带操作名与详情的UnsupportedError
// 入参: op 发生错误的操作名, detail 不支持特性的说明
// 返回: error 不支持特性错误实例
func unsupportedErr(op, detail string) error {
	return &UnsupportedError{Op: op, Detail: detail}
}

// limitErr 构造资源超限的LimitError
// 入参: resource 超限资源类别, limit 允许上限值, required 实际请求量, detail 附加错误说明
// 返回: error 资源超限错误实例
func limitErr(resource string, limit, required uint64, detail string) error {
	return &LimitError{Resource: resource, Limit: limit, Required: required, Detail: detail}
}

// normalizeContext 将空Context规范化为context.Background
// 入参: ctx 调用方传入的Context
// 返回: context.Context 非空Context
func normalizeContext(ctx context.Context) context.Context {
	if ctx == nil {
		return context.Background()
	}
	return ctx
}

// normalizeLimits 将零值字段填充为DefaultLimits安全默认上限，LimitsUnlimited字段保持放开
// 入参: limits 调用方传入的资源上限配置
// 返回: Limits 规范化后的有效资源上限
func normalizeLimits(limits Limits) Limits {
	def := DefaultLimits()
	if limits.MaxInputBytes == 0 {
		limits.MaxInputBytes = def.MaxInputBytes
	}
	if limits.MaxPixels == 0 {
		limits.MaxPixels = def.MaxPixels
	}
	if limits.MaxMemoryBytes == 0 {
		limits.MaxMemoryBytes = def.MaxMemoryBytes
	}
	return limits
}

// limitActive 判断规范化后的单个上限值是否启用有限约束
// 入参: lim 规范化后的单项上限值
// 返回: bool 为真表示启用有限上限校验
func limitActive(lim uint64) bool {
	return lim > 0 && lim != LimitsUnlimited
}

// checkLimitsPixels 校验图像总像素数是否超出Limits.MaxPixels上限
// 入参: limits 资源上限配置, width 图像宽度, height 图像高度
// 返回: error 超限时返回LimitError，否则返回nil
func checkLimitsPixels(limits Limits, width, height uint64) error {
	limits = normalizeLimits(limits)
	if !limitActive(limits.MaxPixels) {
		return nil
	}
	hi, lo := bits.Mul64(width, height)
	if hi != 0 || lo > limits.MaxPixels {
		req := lo
		if hi != 0 {
			req = math.MaxUint64
		}
		return limitErr("pixels", limits.MaxPixels, req, "image dimensions exceed limit")
	}
	return nil
}

// checkLimitsMemory 校验预计内存占用是否超出Limits.MaxMemoryBytes上限
// 入参: limits 资源上限配置, required 预计内存字节数, detail 超限错误说明
// 返回: error 超限时返回LimitError，否则返回nil
func checkLimitsMemory(limits Limits, required uint64, detail string) error {
	limits = normalizeLimits(limits)
	if !limitActive(limits.MaxMemoryBytes) || required <= limits.MaxMemoryBytes {
		return nil
	}
	return limitErr("memory", limits.MaxMemoryBytes, required, detail)
}

// checkLimitsInput 校验输入字节数是否超出Limits.MaxInputBytes上限
// 入参: limits 资源上限配置, required 输入字节数
// 返回: error 超限时返回LimitError，否则返回nil
func checkLimitsInput(limits Limits, required uint64) error {
	limits = normalizeLimits(limits)
	if !limitActive(limits.MaxInputBytes) || required <= limits.MaxInputBytes {
		return nil
	}
	return limitErr("input", limits.MaxInputBytes, required, "input size exceeds limit")
}

// Error 返回格式错误描述
// 返回: string 错误信息文本
func (e *FormatError) Error() string {
	if e == nil {
		return ErrInvalid.Error()
	}
	if e.Op != "" && e.Detail != "" {
		return e.Op + ": invalid jxl format: " + e.Detail
	}
	if e.Op != "" {
		return e.Op + ": invalid jxl format"
	}
	if e.Detail != "" {
		return "invalid jxl format: " + e.Detail
	}
	return ErrInvalid.Error()
}

// Is 判断目标错误是否为哨兵错误ErrInvalid
// 入参: target 目标比较错误
// 返回: bool 是否匹配ErrInvalid
func (e *FormatError) Is(target error) bool {
	return e != nil && target == ErrInvalid
}

// Unwrap 返回底层原因错误或通用哨兵错误ErrInvalid
// 返回: error 底层错误（接收者为nil时返回nil）
func (e *FormatError) Unwrap() error {
	if e == nil {
		return nil
	}
	if e.err != nil {
		return e.err
	}
	return ErrInvalid
}

// Error 返回不支持特性错误描述
// 返回: string 错误信息文本
func (e *UnsupportedError) Error() string {
	if e == nil {
		return ErrUnsupported.Error()
	}
	if e.Op != "" && e.Detail != "" {
		return e.Op + ": unsupported jxl feature: " + e.Detail
	}
	if e.Op != "" {
		return e.Op + ": unsupported jxl feature"
	}
	if e.Detail != "" {
		return "unsupported jxl feature: " + e.Detail
	}
	return ErrUnsupported.Error()
}

// Is 判断目标错误是否为哨兵错误ErrUnsupported
// 入参: target 目标比较错误
// 返回: bool 是否匹配ErrUnsupported
func (e *UnsupportedError) Is(target error) bool {
	return e != nil && target == ErrUnsupported
}

// Unwrap 返回通用哨兵错误ErrUnsupported
// 返回: error 哨兵错误（接收者为nil时返回nil）
func (e *UnsupportedError) Unwrap() error {
	if e == nil {
		return nil
	}
	return ErrUnsupported
}

// Error 返回资源超限错误描述
// 返回: string 错误信息文本
func (e *LimitError) Error() string {
	if e == nil {
		return ErrLimit.Error()
	}
	if e.Resource != "" && e.Limit > 0 && e.Required > 0 {
		if e.Detail != "" {
			return fmt.Sprintf("jxl %s limit exceeded (%d > %d): %s", e.Resource, e.Required, e.Limit, e.Detail)
		}
		return fmt.Sprintf("jxl %s limit exceeded (%d > %d)", e.Resource, e.Required, e.Limit)
	}
	if e.Resource != "" {
		if e.Detail != "" {
			return fmt.Sprintf("jxl %s limit exceeded: %s", e.Resource, e.Detail)
		}
		return fmt.Sprintf("jxl %s limit exceeded", e.Resource)
	}
	if e.Detail != "" {
		return "jxl limit exceeded: " + e.Detail
	}
	return ErrLimit.Error()
}

// Is 判断目标错误是否为哨兵错误ErrLimit
// 入参: target 目标比较错误
// 返回: bool 是否匹配ErrLimit
func (e *LimitError) Is(target error) bool {
	return e != nil && target == ErrLimit
}

// Unwrap 返回通用哨兵错误ErrLimit
// 返回: error 哨兵错误（接收者为nil时返回nil）
func (e *LimitError) Unwrap() error {
	if e == nil {
		return nil
	}
	return ErrLimit
}
