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

//go:build amd64

package jxlgo

import "unsafe"

// simdHasAVX2 记录当前amd64处理器与操作系统是否同时支持AVX2指令集
var simdHasAVX2 = cpuHasAVX2()

// cpuHasAVX2 通过CPUID与XGETBV探测当前环境是否支持AVX2与操作系统YMM上下文保存
// 返回: bool 支持AVX2返回true
func cpuHasAVX2() bool

// gaborishRowAVX2 使用AVX2指令集8像素并行计算单行3x3对称Gaborish卷积
// 入参: args 行指针、长度与归一化卷积权重参数结构体
//
//go:noescape
func gaborishRowAVX2(args *gaborishRowArgs)

// epfSADHorizVert3ChAVX2 使用AVX2指令集8像素并行计算三通道单行水平与垂直加权SAD
// 入参: args 源行指针、目标H/V行指针与通道权重参数结构体
//
//go:noescape
func epfSADHorizVert3ChAVX2(args *epfSADHVArgs)

// epfStep1Row3ChAVX2 使用AVX2指令集8像素并行执行EPF Step1三通道单行滤波
// 入参: args 源行指针、H/V行指针、逆强度表与输出行指针参数结构体
//
//go:noescape
func epfStep1Row3ChAVX2(args *epfStep1Row3ChArgs)

// epfStep2Row3ChAVX2 使用AVX2指令集8像素并行执行EPF Step2三通道单行滤波
// 入参: args 源行指针、逆强度表、通道权重与输出行指针参数结构体
//
//go:noescape
func epfStep2Row3ChAVX2(args *epfStep2Row3ChArgs)

// epfStep0Row3ChAVX2 使用AVX2指令集8像素并行执行EPF Step0三通道单行滤波
// 入参: args 7行源指针表、逆强度表、通道权重与输出行指针参数结构体
//
//go:noescape
func epfStep0Row3ChAVX2(args *epfStep0Row3ChArgs)

// idct2D8x8F32AVX2 使用AVX2全寄存器融合执行单精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
//
//go:noescape
func idct2D8x8F32AVX2(args *idctColF32Args)

// idctCol16F32AVX2 使用AVX2指令集8列并行执行单精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol16F32AVX2(args *idctColF32Args)

// idctCol32F32AVX2 使用AVX2指令集8列并行执行单精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol32F32AVX2(args *idctColF32Args)

// idct2D8x8F64AVX2 使用AVX2指令集4列并行执行双精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
//
//go:noescape
func idct2D8x8F64AVX2(args *idctColF64Args)

// idctCol16F64AVX2 使用AVX2指令集4列并行执行双精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol16F64AVX2(args *idctColF64Args)

// idctCol32F64AVX2 使用AVX2指令集4列并行执行双精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
//
//go:noescape
func idctCol32F64AVX2(args *idctColF64Args)

// xybToLinearSRGBAVX2 使用AVX2指令集8像素并行就地将XYB转换为线性sRGB
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
//
//go:noescape
func xybToLinearSRGBAVX2(args *xybRowArgs)

// ycbcrToRGBAVX2 使用AVX2指令集8像素并行就地将JXL YCbCr转换为RGB
// 入参: args 三通道切片指针与长度参数结构体
//
//go:noescape
func ycbcrToRGBAVX2(args *ycbcrRowArgs)

// srgbOETFAVX2 使用AVX2指令集8像素并行计算单精度sRGB光电传递函数，遇超大或非有限数时返回剩余未处理索引
// 入参: args 单精度切片指针与长度参数结构体
// 返回: int64 向量主循环已完成处理的元素数量
//
//go:noescape
func srgbOETFAVX2(args *srgbSliceArgs) int64

// srgbEOTFAVX2 使用AVX2指令集8像素并行计算单精度sRGB电光传递函数，遇超大或非有限数时返回剩余未处理索引
// 入参: args 单精度切片指针与长度参数结构体
// 返回: int64 向量主循环已完成处理的元素数量
//
//go:noescape
func srgbEOTFAVX2(args *srgbSliceArgs) int64

// gaborishRowSIMD 按硬件能力分发至AVX2或纯Go实现执行Gaborish单行卷积
// 入参: args 行指针、长度与卷积权重参数结构体
func gaborishRowSIMD(args *gaborishRowArgs) {
	if simdHasAVX2 {
		gaborishRowAVX2(args)
		return
	}
	gaborishRowGo(args)
}

// epfSADHorizVert3ChSIMD 按硬件能力分发至AVX2或纯Go实现执行三通道水平垂直加权SAD计算
// 入参: args 源行指针、目标H/V行指针与通道权重参数结构体
func epfSADHorizVert3ChSIMD(args *epfSADHVArgs) {
	if simdHasAVX2 {
		epfSADHorizVert3ChAVX2(args)
		return
	}
	epfSADHorizVert3ChGo(args)
}

// epfStep1Row3ChSIMD 按硬件能力分发至AVX2或纯Go实现执行EPF Step1三通道单行滤波
// 入参: args 源行指针、H/V行指针、逆强度表与输出行指针参数结构体
func epfStep1Row3ChSIMD(args *epfStep1Row3ChArgs) {
	if simdHasAVX2 {
		epfStep1Row3ChAVX2(args)
		return
	}
	epfStep1Row3ChGo(args)
}

// epfStep2Row3ChSIMD 按硬件能力分发至AVX2或纯Go实现执行EPF Step2三通道单行滤波
// 入参: args 源行指针、逆强度表、通道权重与输出行指针参数结构体
func epfStep2Row3ChSIMD(args *epfStep2Row3ChArgs) {
	if simdHasAVX2 {
		epfStep2Row3ChAVX2(args)
		return
	}
	epfStep2Row3ChGo(args)
}

// epfStep0Row3ChSIMD 按硬件能力分发至AVX2或纯Go实现执行EPF Step0三通道单行滤波
// 入参: args 7行源指针表、逆强度表、通道权重与输出行指针参数结构体
func epfStep0Row3ChSIMD(args *epfStep0Row3ChArgs) {
	if simdHasAVX2 {
		epfStep0Row3ChAVX2(args)
		return
	}
	epfStep0Row3ChGo(args)
}

// idct2D8x8F32SIMD 按硬件能力分发至AVX2或纯Go实现执行单精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F32SIMD(args *idctColF32Args) {
	if simdHasAVX2 {
		idct2D8x8F32AVX2(args)
		return
	}
	idct2D8x8F32Go(args)
}

// idctCol16F32SIMD 按硬件能力与列对齐分发至AVX2或纯Go实现执行单精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F32SIMD(args *idctColF32Args) {
	if simdHasAVX2 && args.cols > 0 && (args.cols&7) == 0 {
		idctCol16F32AVX2(args)
		return
	}
	idctCol16F32Go(args)
}

// idctCol32F32SIMD 按硬件能力与列对齐分发至AVX2或纯Go实现执行单精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F32SIMD(args *idctColF32Args) {
	if simdHasAVX2 && args.cols > 0 && (args.cols&7) == 0 {
		idctCol32F32AVX2(args)
		return
	}
	idctCol32F32Go(args)
}

// idct2D8x8F64SIMD 按硬件能力分发至AVX2或纯Go实现执行双精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F64SIMD(args *idctColF64Args) {
	if simdHasAVX2 {
		idct2D8x8F64AVX2(args)
		return
	}
	idct2D8x8F64Go(args)
}

// idctCol16F64SIMD 按硬件能力与列对齐分发至AVX2或纯Go实现执行双精度16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F64SIMD(args *idctColF64Args) {
	if simdHasAVX2 && args.cols > 0 && (args.cols&3) == 0 {
		idctCol16F64AVX2(args)
		return
	}
	idctCol16F64Go(args)
}

// idctCol32F64SIMD 按硬件能力与列对齐分发至AVX2或纯Go实现执行双精度32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F64SIMD(args *idctColF64Args) {
	if simdHasAVX2 && args.cols > 0 && (args.cols&3) == 0 {
		idctCol32F64AVX2(args)
		return
	}
	idctCol32F64Go(args)
}

// xybToLinearSRGBSIMD 按硬件能力分发至AVX2或纯Go实现执行XYB至线性sRGB转换
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
func xybToLinearSRGBSIMD(args *xybRowArgs) {
	if simdHasAVX2 {
		xybToLinearSRGBAVX2(args)
		return
	}
	xybToLinearSRGBGo(args)
}

// ycbcrToRGBSIMD 按硬件能力分发至AVX2或纯Go实现执行YCbCr至RGB转换
// 入参: args 三通道切片指针与长度参数结构体
func ycbcrToRGBSIMD(args *ycbcrRowArgs) {
	if simdHasAVX2 {
		ycbcrToRGBAVX2(args)
		return
	}
	ycbcrToRGBGo(args)
}

// srgbOETFSliceSIMD 按硬件能力分发至AVX2或纯Go实现执行sRGB光电传递函数转换
// 入参: args 单精度切片指针与长度参数结构体
func srgbOETFSliceSIMD(args *srgbSliceArgs) {
	if args.n <= 0 {
		return
	}
	if simdHasAVX2 && args.n >= 8 {
		done := srgbOETFAVX2(args)
		if done >= args.n {
			return
		}
		tail := srgbSliceArgs{plane: (*float32)(unsafe.Add(unsafe.Pointer(args.plane), uintptr(done)*4)), n: args.n - done}
		srgbOETFSliceGo(&tail)
		return
	}
	srgbOETFSliceGo(args)
}

// srgbEOTFSliceSIMD 按硬件能力分发至AVX2或纯Go实现执行sRGB电光传递函数转换
// 入参: args 单精度切片指针与长度参数结构体
func srgbEOTFSliceSIMD(args *srgbSliceArgs) {
	if args.n <= 0 {
		return
	}
	if simdHasAVX2 && args.n >= 8 {
		done := srgbEOTFAVX2(args)
		if done >= args.n {
			return
		}
		tail := srgbSliceArgs{plane: (*float32)(unsafe.Add(unsafe.Pointer(args.plane), uintptr(done)*4)), n: args.n - done}
		srgbEOTFSliceGo(&tail)
		return
	}
	srgbEOTFSliceGo(args)
}
