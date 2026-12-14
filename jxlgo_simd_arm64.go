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

//go:build arm64

package jxlgo

import "unsafe"

// gaborishRowNEON 使用ARM64 NEON指令集4像素并行计算单行3x3对称Gaborish卷积
// 入参: args 行指针、长度与归一化卷积权重参数结构体
//
//go:noescape
func gaborishRowNEON(args *gaborishRowArgs)

// epfSADHorizVert3ChNEON 使用ARM64 NEON指令集4像素并行计算三通道单行水平与垂直加权SAD
// 入参: args 源行指针、目标H/V行指针与通道权重参数结构体
//
//go:noescape
func epfSADHorizVert3ChNEON(args *epfSADHVArgs)

// epfStep1Row3ChNEON 使用ARM64 NEON指令集4像素并行执行EPF Step1三通道单行滤波
// 入参: args 源行指针、H/V行指针、逆强度表与输出行指针参数结构体
//
//go:noescape
func epfStep1Row3ChNEON(args *epfStep1Row3ChArgs)

// epfStep2Row3ChNEON 使用ARM64 NEON指令集4像素并行执行EPF Step2三通道单行滤波
// 入参: args 源行指针、逆强度表、通道权重与输出行指针参数结构体
//
//go:noescape
func epfStep2Row3ChNEON(args *epfStep2Row3ChArgs)

// epfStep0Row3ChNEON 使用ARM64 NEON指令集4像素并行执行EPF Step0三通道单行滤波
// 入参: args 7行源指针表、逆强度表、通道权重与输出行指针参数结构体
//
//go:noescape
func epfStep0Row3ChNEON(args *epfStep0Row3ChArgs)

// idct2D8x8F32NEON 使用ARM64 NEON指令集4列并行执行单精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
//
//go:noescape
func idct2D8x8F32NEON(args *idctColF32Args)

// idctCol16F32NEON 使用ARM64 NEON指令集4列并行执行单精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol16F32NEON(args *idctColF32Args)

// idctCol32F32NEON 使用ARM64 NEON指令集4列并行执行单精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol32F32NEON(args *idctColF32Args)

// idct2D8x8F64NEON 使用ARM64 NEON指令集2列并行执行双精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
//
//go:noescape
func idct2D8x8F64NEON(args *idctColF64Args)

// idctCol16F64NEON 使用ARM64 NEON指令集2列并行执行双精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol16F64NEON(args *idctColF64Args)

// idctCol32F64NEON 使用ARM64 NEON指令集2列并行执行双精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol32F64NEON(args *idctColF64Args)

// xybToLinearSRGBNEON 使用ARM64 NEON指令集4像素并行就地将XYB转换为线性sRGB
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
//
//go:noescape
func xybToLinearSRGBNEON(args *xybRowArgs)

// ycbcrToRGBNEON 使用ARM64 NEON指令集4像素并行就地将JXL YCbCr转换为RGB
// 入参: args 三通道切片指针与长度参数结构体
//
//go:noescape
func ycbcrToRGBNEON(args *ycbcrRowArgs)

// srgbOETFNEON 使用ARM64 NEON指令集4像素并行计算单精度sRGB光电传递函数，遇超大或非有限数时返回已完成索引
// 入参: args 单精度切片指针与长度参数结构体
// 返回: int64 向量主循环已完成处理的元素数量
//
//go:noescape
func srgbOETFNEON(args *srgbSliceArgs) int64

// srgbEOTFNEON 使用ARM64 NEON指令集4像素并行计算单精度sRGB电光传递函数，遇超大或非有限数时返回已完成索引
// 入参: args 单精度切片指针与长度参数结构体
// 返回: int64 向量主循环已完成处理的元素数量
//
//go:noescape
func srgbEOTFNEON(args *srgbSliceArgs) int64

// gaborishRowSIMD 调用ARM64 NEON实现执行Gaborish单行卷积
// 入参: args 行指针、长度与卷积权重参数结构体
func gaborishRowSIMD(args *gaborishRowArgs) {
	gaborishRowNEON(args)
}

// epfSADHorizVert3ChSIMD 调用ARM64 NEON实现执行三通道水平垂直加权SAD计算
// 入参: args 源行指针、目标H/V行指针与通道权重参数结构体
func epfSADHorizVert3ChSIMD(args *epfSADHVArgs) {
	epfSADHorizVert3ChNEON(args)
}

// epfStep1Row3ChSIMD 调用ARM64 NEON实现执行EPF Step1三通道单行滤波
// 入参: args 源行指针、H/V行指针、逆强度表与输出行指针参数结构体
func epfStep1Row3ChSIMD(args *epfStep1Row3ChArgs) {
	epfStep1Row3ChNEON(args)
}

// epfStep2Row3ChSIMD 调用ARM64 NEON实现执行EPF Step2三通道单行滤波
// 入参: args 源行指针、逆强度表、通道权重与输出行指针参数结构体
func epfStep2Row3ChSIMD(args *epfStep2Row3ChArgs) {
	epfStep2Row3ChNEON(args)
}

// epfStep0Row3ChSIMD 调用ARM64 NEON实现执行EPF Step0三通道单行滤波
// 入参: args 7行源指针表、逆强度表、通道权重与输出行指针参数结构体
func epfStep0Row3ChSIMD(args *epfStep0Row3ChArgs) {
	epfStep0Row3ChNEON(args)
}

// idct2D8x8F32SIMD 调用ARM64 NEON实现执行单精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F32SIMD(args *idctColF32Args) {
	idct2D8x8F32NEON(args)
}

// idctCol16F32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F32SIMD(args *idctColF32Args) {
	if args.cols > 0 && (args.cols&3) == 0 {
		idctCol16F32NEON(args)
		return
	}
	idctCol16F32Go(args)
}

// idctCol32F32SIMD 按列对齐调用ARM64 NEON或纯Go实现执行单精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F32SIMD(args *idctColF32Args) {
	if args.cols > 0 && (args.cols&3) == 0 {
		idctCol32F32NEON(args)
		return
	}
	idctCol32F32Go(args)
}

// idct2D8x8F64SIMD 调用ARM64 NEON实现执行双精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F64SIMD(args *idctColF64Args) {
	idct2D8x8F64NEON(args)
}

// idctCol16F64SIMD 按列对齐调用ARM64 NEON或纯Go实现执行双精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F64SIMD(args *idctColF64Args) {
	if args.cols > 0 && (args.cols&1) == 0 {
		idctCol16F64NEON(args)
		return
	}
	idctCol16F64Go(args)
}

// idctCol32F64SIMD 按列对齐调用ARM64 NEON或纯Go实现执行双精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F64SIMD(args *idctColF64Args) {
	if args.cols > 0 && (args.cols&1) == 0 {
		idctCol32F64NEON(args)
		return
	}
	idctCol32F64Go(args)
}

// xybToLinearSRGBSIMD 调用ARM64 NEON实现执行XYB至线性sRGB转换
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
func xybToLinearSRGBSIMD(args *xybRowArgs) {
	xybToLinearSRGBNEON(args)
}

// ycbcrToRGBSIMD 调用ARM64 NEON实现执行YCbCr至RGB转换
// 入参: args 三通道切片指针与长度参数结构体
func ycbcrToRGBSIMD(args *ycbcrRowArgs) {
	ycbcrToRGBNEON(args)
}

// srgbOETFSliceSIMD 调用ARM64 NEON实现执行sRGB光电传递函数转换，尾段或特殊值自动回退纯Go处理
// 入参: args 单精度切片指针与长度参数结构体
func srgbOETFSliceSIMD(args *srgbSliceArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := srgbOETFNEON(args)
		if done >= args.n {
			return
		}
		tail := srgbSliceArgs{plane: (*float32)(unsafe.Add(unsafe.Pointer(args.plane), uintptr(done)*4)), n: args.n - done}
		srgbOETFSliceGo(&tail)
		return
	}
	srgbOETFSliceGo(args)
}

// srgbEOTFSliceSIMD 调用ARM64 NEON实现执行sRGB电光传递函数转换，尾段或特殊值自动回退纯Go处理
// 入参: args 单精度切片指针与长度参数结构体
func srgbEOTFSliceSIMD(args *srgbSliceArgs) {
	if args.n <= 0 {
		return
	}
	if args.n >= 4 {
		done := srgbEOTFNEON(args)
		if done >= args.n {
			return
		}
		tail := srgbSliceArgs{plane: (*float32)(unsafe.Add(unsafe.Pointer(args.plane), uintptr(done)*4)), n: args.n - done}
		srgbEOTFSliceGo(&tail)
		return
	}
	srgbEOTFSliceGo(args)
}
