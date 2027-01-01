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
	"bytes"
	"context"
	"image"
	"io"
)

// init 向标准库image包注册裸码流与容器两种JXL图像格式解码器
func init() {
	image.RegisterFormat("jxl", "\xff\x0a", Decode, DecodeConfig)
	image.RegisterFormat("jxl", "\x00\x00\x00\x0cJXL \r\n\x87\n", Decode, DecodeConfig)
}

// Decode 解码JXL图像并返回标准库image.Image，默认保留原色域不隐式执行ICC与色调映射，需sRGB显示请设置OutputColorEncoding或使用Raster.Display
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

// DecodeContext 使用Context和选项解码JXL图像，默认保留原色域不隐式执行ICC与色调映射，需sRGB显示请设置OutputColorEncoding或使用Raster.Display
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

// DecodeBytesContext 从只读内存字节切片零拷贝解码JXL图像，默认保留原色域不隐式执行ICC与色调映射
// 入参: ctx 取消控制Context, data 完整JXL容器或裸码流字节切片, opts 解码选项（nil采用默认配置）
// 返回: image.Image 解码后的图像, error 解码错误
func DecodeBytesContext(ctx context.Context, data []byte, opts *DecodeOptions) (image.Image, error) {
	dec, err := NewDecoderBytes(ctx, data, opts)
	if err != nil {
		return nil, err
	}
	defer dec.Close()
	return dec.DecodeImage(ctx)
}

// DecodeRaster 使用Context和选项解码主图像并返回高精度多通道Raster
// 入参: ctx 取消控制Context, r JXL输入流, opts 解码选项（nil采用默认配置）
// 返回: *Raster 解码得到的高精度光栅图像, error 解码错误
func DecodeRaster(ctx context.Context, r io.Reader, opts *DecodeOptions) (*Raster, error) {
	dec, err := NewDecoder(ctx, r, opts)
	if err != nil {
		return nil, err
	}
	defer dec.Close()
	return dec.Decode(ctx)
}

// DecodeRasterBytes 从只读内存字节切片零拷贝解码主图像并返回高精度多通道Raster
// 入参: ctx 取消控制Context, data 完整JXL容器或裸码流字节切片, opts 解码选项（nil采用默认配置）
// 返回: *Raster 解码得到的高精度光栅图像, error 解码错误
func DecodeRasterBytes(ctx context.Context, data []byte, opts *DecodeOptions) (*Raster, error) {
	dec, err := NewDecoderBytes(ctx, data, opts)
	if err != nil {
		return nil, err
	}
	defer dec.Close()
	return dec.Decode(ctx)
}

// DecodeAll 使用Context和选项解码全部可见帧并返回完整动画序列
// 入参: ctx 取消控制Context, r JXL输入流, opts 解码选项（nil采用默认配置）
// 返回: *Animation 解码得到的动画序列, error 解码错误
func DecodeAll(ctx context.Context, r io.Reader, opts *DecodeOptions) (*Animation, error) {
	dec, err := NewDecoder(ctx, r, opts)
	if err != nil {
		return nil, err
	}
	defer dec.Close()
	return dec.DecodeAll(ctx)
}

// DecodeHDR 使用Context和选项解码主图像并在存在jhgm增益图盒时合成目标Headroom的HDR光栅
// 入参: ctx 取消控制Context, r JXL输入流, displayHeadroom 目标显示对数动态范围余量（0表示SDR，正数表示HDR增益档位）, opts 解码选项（nil采用默认配置）
// 返回: *Raster 合成后的高精度光栅图像, error 解码或增益图合成错误
func DecodeHDR(ctx context.Context, r io.Reader, displayHeadroom float64, opts *DecodeOptions) (*Raster, error) {
	dec, err := NewDecoder(ctx, r, opts)
	if err != nil {
		return nil, err
	}
	defer dec.Close()
	return dec.DecodeHDR(ctx, displayHeadroom)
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
	if err := validateDecodeOptions(o); err != nil {
		return image.Config{}, err
	}
	var hdr *codestreamHeader
	var level uint8
	var err error
	switch v := r.(type) {
	case *bytes.Reader:
		if v == nil {
			return image.Config{}, formatErr("decoder", "nil reader")
		}
		cp := *v
		var capW bytesSliceCapture
		_, _ = cp.WriteTo(&capW)
		hdr, level, err = readCodestreamHeaderWithLevelBytes(ctx, capW.data, o.Limits)
	case *bytes.Buffer:
		if v == nil {
			return image.Config{}, formatErr("decoder", "nil reader")
		}
		hdr, level, err = readCodestreamHeaderWithLevelBytes(ctx, v.Bytes(), o.Limits)
	default:
		hdr, level, err = readCodestreamHeaderWithLevelStreaming(ctx, r, o.Limits)
	}
	if err != nil {
		return image.Config{}, err
	}
	if o.StrictLevel {
		if err := validateStrictCodestreamLevel(hdr, level); err != nil {
			return image.Config{}, err
		}
	}
	if !o.Crop.Empty() {
		if _, _, err := resolveDecodeCrop(o.Crop, hdr, o); err != nil {
			return image.Config{}, err
		}
	}
	return configFromHeader(hdr, o), nil
}

// DecodeConfigBytes 从只读内存字节切片零拷贝轻量解析JXL图像尺寸与颜色模型配置，跳过brob解压与EXIF/XMP/ICC等无关容器盒
// 入参: ctx 取消控制Context, data 完整JXL容器或裸码流字节切片, opts 解码选项（nil采用默认配置）
// 返回: image.Config 图像配置, error 解析错误
func DecodeConfigBytes(ctx context.Context, data []byte, opts *DecodeOptions) (image.Config, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return image.Config{}, err
	}
	var o DecodeOptions
	if opts != nil {
		o = *opts
	}
	if err := validateDecodeOptions(o); err != nil {
		return image.Config{}, err
	}
	hdr, level, err := readCodestreamHeaderWithLevelBytes(ctx, data, o.Limits)
	if err != nil {
		return image.Config{}, err
	}
	if o.StrictLevel {
		if err := validateStrictCodestreamLevel(hdr, level); err != nil {
			return image.Config{}, err
		}
	}
	if !o.Crop.Empty() {
		if _, _, err := resolveDecodeCrop(o.Crop, hdr, o); err != nil {
			return image.Config{}, err
		}
	}
	return configFromHeader(hdr, o), nil
}
