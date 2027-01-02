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
)

// ErrInvalid 表示码流、容器或参数不符合规范
var ErrInvalid = errors.New("invalid jxl data")

// ErrUnsupported 表示当前操作不支持的特性
var ErrUnsupported = errors.New("unsupported jxl feature")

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

// normalizeContext 将空Context规范化为context.Background
// 入参: ctx 调用方传入的Context
// 返回: context.Context 非空Context
func normalizeContext(ctx context.Context) context.Context {
	if ctx == nil {
		return context.Background()
	}
	return ctx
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
