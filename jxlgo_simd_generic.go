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

//go:build !amd64 && !arm64

package jxlgo

// gaborishRowSIMD 回退至纯Go标量Gaborish单行卷积实现
// 入参: args 行指针、长度与卷积权重参数结构体
func gaborishRowSIMD(args *gaborishRowArgs) {
	gaborishRowGo(args)
}

// epfSADHorizVert3ChSIMD 回退至纯Go标量三通道水平垂直加权SAD实现
// 入参: args 源行指针、目标H/V行指针与通道权重参数结构体
func epfSADHorizVert3ChSIMD(args *epfSADHVArgs) {
	epfSADHorizVert3ChGo(args)
}

// epfStep1Row3ChSIMD 回退至纯Go标量EPF Step1三通道单行滤波实现
// 入参: args 源行指针、H/V行指针、逆强度表与输出行指针参数结构体
func epfStep1Row3ChSIMD(args *epfStep1Row3ChArgs) {
	epfStep1Row3ChGo(args)
}

// epfStep2Row3ChSIMD 回退至纯Go标量EPF Step2三通道单行滤波实现
// 入参: args 源行指针、逆强度表、通道权重与输出行指针参数结构体
func epfStep2Row3ChSIMD(args *epfStep2Row3ChArgs) {
	epfStep2Row3ChGo(args)
}

// epfStep0Row3ChSIMD 回退至纯Go标量EPF Step0三通道单行滤波实现
// 入参: args 7行源指针表、逆强度表、通道权重与输出行指针参数结构体
func epfStep0Row3ChSIMD(args *epfStep0Row3ChArgs) {
	epfStep0Row3ChGo(args)
}

// idct2D8x8F32SIMD 回退至纯Go标量单精度8x8二维IDCT实现
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F32SIMD(args *idctColF32Args) {
	idct2D8x8F32Go(args)
}

// idctCol16F32SIMD 回退至纯Go标量单精度16行逐列IDCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F32SIMD(args *idctColF32Args) {
	idctCol16F32Go(args)
}

// idctCol32F32SIMD 回退至纯Go标量单精度32行逐列IDCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F32SIMD(args *idctColF32Args) {
	idctCol32F32Go(args)
}

// idct2D8x8F64SIMD 回退至纯Go标量双精度8x8二维IDCT实现
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F64SIMD(args *idctColF64Args) {
	idct2D8x8F64Go(args)
}

// idctCol16F64SIMD 回退至纯Go标量双精度16行逐列IDCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F64SIMD(args *idctColF64Args) {
	idctCol16F64Go(args)
}

// idctCol32F64SIMD 回退至纯Go标量双精度32行逐列IDCT实现
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F64SIMD(args *idctColF64Args) {
	idctCol32F64Go(args)
}

// xybToLinearSRGBSIMD 回退至纯Go标量XYB至线性sRGB转换实现
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
func xybToLinearSRGBSIMD(args *xybRowArgs) {
	xybToLinearSRGBGo(args)
}

// ycbcrToRGBSIMD 回退至纯Go标量YCbCr至RGB转换实现
// 入参: args 三通道切片指针与长度参数结构体
func ycbcrToRGBSIMD(args *ycbcrRowArgs) {
	ycbcrToRGBGo(args)
}

// srgbOETFSliceSIMD 回退至纯Go标量sRGB光电传递函数切片转换实现
// 入参: args 单精度切片指针与长度参数结构体
func srgbOETFSliceSIMD(args *srgbSliceArgs) {
	srgbOETFSliceGo(args)
}

// srgbEOTFSliceSIMD 回退至纯Go标量sRGB电光传递函数切片转换实现
// 入参: args 单精度切片指针与长度参数结构体
func srgbEOTFSliceSIMD(args *srgbSliceArgs) {
	srgbEOTFSliceGo(args)
}
