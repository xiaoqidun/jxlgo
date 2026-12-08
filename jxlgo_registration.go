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
	"image"
	"io"
)

// init 向标准库image包注册裸码流与容器两种JXL图像格式解码器
func init() {
	image.RegisterFormat("jxl", "\xff\x0a", Decode, DecodeConfig)
	image.RegisterFormat("jxl", "\x00\x00\x00\x0cJXL \r\n\x87\n", Decode, DecodeConfig)
}

// Decode 解码JXL图像并返回标准库image.Image
// 入参: r JXL输入流
// 返回: image.Image 解码后的图像, error 解码错误
func Decode(r io.Reader) (image.Image, error) {
	return DecodeContext(context.Background(), r, nil)
}

// DecodeConfig 仅解析JXL图像尺寸与颜色模型配置
// 入参: r JXL输入流
// 返回: image.Config 图像配置, error 解析错误
func DecodeConfig(r io.Reader) (image.Config, error) {
	return DecodeConfigContext(context.Background(), r, nil)
}

// DecodeContext 使用Context和选项解码JXL图像
// 入参: ctx 取消控制Context, r JXL输入流, opts 解码选项（nil采用默认配置）
// 返回: image.Image 解码后的图像, error 解码错误
func DecodeContext(ctx context.Context, r io.Reader, opts *DecodeOptions) (image.Image, error) {
	dec, err := NewDecoder(ctx, r, opts)
	if err != nil {
		return nil, err
	}
	defer dec.Close()
	return dec.DecodeImage(ctx)
}

// DecodeConfigContext 使用Context和选项流式仅读头解析JXL图像配置
// 入参: ctx 取消控制Context, r JXL输入流, opts 解码选项（nil采用默认配置）
// 返回: image.Config 图像配置, error 解析错误
func DecodeConfigContext(ctx context.Context, r io.Reader, opts *DecodeOptions) (image.Config, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return image.Config{}, err
	}
	var o DecodeOptions
	if opts != nil {
		o = *opts
	}
	hdr, level, err := readCodestreamHeaderWithLevelStreaming(ctx, r, o.Limits)
	if err != nil {
		return image.Config{}, err
	}
	if o.StrictLevel {
		if err := validateStrictCodestreamLevel(hdr, level); err != nil {
			return image.Config{}, err
		}
	}
	return configFromHeader(hdr, o), nil
}
