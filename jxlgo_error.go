// Copyright 2026 肖其顿 (XIAO QI DUN)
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

// ErrClosed 表示解码器已关闭
var ErrClosed = errors.New("jxl decoder is closed")

// FormatError 表示码流、容器或参数格式错误
type FormatError struct {
	Op     string
	Detail string
}

// UnsupportedError 表示不支持的格式特性或处理能力
type UnsupportedError struct {
	Op     string
	Detail string
}

// LimitError 表示输入、像素或工作内存超出上限
type LimitError struct {
	Resource string
	Limit    uint64
	Required uint64
	Detail   string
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

// Unwrap 返回底层哨兵错误ErrInvalid
// 返回: error 底层错误（接收者为nil时返回nil）
func (e *FormatError) Unwrap() error {
	if e == nil {
		return nil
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

// Unwrap 返回底层哨兵错误ErrUnsupported
// 返回: error 底层错误（接收者为nil时返回nil）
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

// Unwrap 返回底层哨兵错误ErrLimit
// 返回: error 底层错误（接收者为nil时返回nil）
func (e *LimitError) Unwrap() error {
	if e == nil {
		return nil
	}
	return ErrLimit
}

// formatErr 构造带操作名与详情的FormatError
// 入参: op 发生错误的操作名, detail 具体格式错误说明
// 返回: error 格式错误实例
func formatErr(op, detail string) error {
	return &FormatError{Op: op, Detail: detail}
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

// checkLimitsPixels 校验图像总像素数是否超出Limits.MaxPixels上限
// 入参: limits 资源上限配置, width 图像宽度, height 图像高度
// 返回: error 超限时返回LimitError，否则返回nil
func checkLimitsPixels(limits Limits, width, height uint64) error {
	if limits.MaxPixels == 0 {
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
	if limits.MaxMemoryBytes == 0 || required <= limits.MaxMemoryBytes {
		return nil
	}
	return limitErr("memory", limits.MaxMemoryBytes, required, detail)
}

// checkLimitsInput 校验输入字节数是否超出Limits.MaxInputBytes上限
// 入参: limits 资源上限配置, required 输入字节数
// 返回: error 超限时返回LimitError，否则返回nil
func checkLimitsInput(limits Limits, required uint64) error {
	if limits.MaxInputBytes == 0 || required <= limits.MaxInputBytes {
		return nil
	}
	return limitErr("input", limits.MaxInputBytes, required, "input size exceeds limit")
}
