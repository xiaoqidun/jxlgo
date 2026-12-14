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
	"math"
	"unsafe"
)

// epfStep0NeighborOffsets 保存EPF Step0的12个邻域在行指针表中的行索引与字节偏移
var (
	epfStep0NeighborOffsets = [12][2]int64{
		{3, -4}, {3, 4}, {2, 0}, {4, 0},
		{2, 4}, {4, 4}, {4, -4}, {2, -4},
		{3, -8}, {3, 8}, {5, 0}, {1, 0},
	}
	idctSIMDConstF64 = buildIDCTConstF64()
	idctSIMDConstF32 = buildIDCTConstF32(&idctSIMDConstF64)
	ycbcrSIMDConsts  = [5]float32{
		float32(128.0 / 255.0),
		float32(1.402),
		float32(0.34413628620102214),
		float32(0.71413628620102214),
		float32(1.772),
	}
	srgbSIMDConsts = [31]uint32{
		0x7fffffff,
		0x80000000,
		0x58800000,
		0x004afb0d,
		0x007fffff,
		0x3f3504f3,
		127,
		math.Float32bits(1.0),
		math.Float32bits(float32(2.0 / math.Ln2)),
		math.Float32bits(float32(2.0 / (3.0 * math.Ln2))),
		math.Float32bits(float32(2.0 / (5.0 * math.Ln2))),
		math.Float32bits(float32(2.0 / (7.0 * math.Ln2))),
		math.Float32bits(float32(2.0 / (9.0 * math.Ln2))),
		0x4b400000,
		0x4b3fff81,
		math.Float32bits(float32(math.Ln2)),
		math.Float32bits(float32(math.Ln2 * math.Ln2 / 2.0)),
		math.Float32bits(float32(math.Ln2 * math.Ln2 * math.Ln2 / 6.0)),
		math.Float32bits(float32(math.Pow(math.Ln2, 4) / 24.0)),
		math.Float32bits(float32(math.Pow(math.Ln2, 5) / 120.0)),
		math.Float32bits(float32(math.Pow(math.Ln2, 6) / 720.0)),
		math.Float32bits(float32(math.Pow(math.Ln2, 7) / 5040.0)),
		math.Float32bits(0.0031308),
		math.Float32bits(12.92),
		math.Float32bits(float32(1.0 / 2.4)),
		math.Float32bits(1.055),
		math.Float32bits(0.055),
		math.Float32bits(0.04045),
		math.Float32bits(float32(1.0 / 12.92)),
		math.Float32bits(float32(1.0 / 1.055)),
		math.Float32bits(2.4),
	}
)

// gaborishRowArgs 封装Gaborish单行SIMD计算所需的行指针、长度与卷积权重
type gaborishRowArgs struct {
	rM  *float32
	r0  *float32
	rP  *float32
	dst *float32
	n   int64
	wc  float32
	wa  float32
	wd  float32
}

// epfSADHVArgs 封装EPF Step1单行三通道水平与垂直加权SAD计算参数
type epfSADHVArgs struct {
	p0M *float32
	p0C *float32
	p1M *float32
	p1C *float32
	p2M *float32
	p2C *float32
	h   *float32
	v   *float32
	n   int64
	s0  float32
	s1  float32
	s2  float32
}

// epfStep1Row3ChArgs 封装EPF Step1单行三通道基于预计算H/V的滤波参数
type epfStep1Row3ChArgs struct {
	p0M *float32
	p0C *float32
	p0P *float32
	p1M *float32
	p1C *float32
	p1P *float32
	p2M *float32
	p2C *float32
	p2P *float32
	hM  *float32
	hC  *float32
	hP  *float32
	vM  *float32
	vC  *float32
	vP1 *float32
	vP2 *float32
	inv *float32
	o0  *float32
	o1  *float32
	o2  *float32
	n   int64
}

// epfStep2Row3ChArgs 封装EPF Step2单行三通道滤波参数
type epfStep2Row3ChArgs struct {
	p0M *float32
	p0C *float32
	p0P *float32
	p1M *float32
	p1C *float32
	p1P *float32
	p2M *float32
	p2C *float32
	p2P *float32
	inv *float32
	o0  *float32
	o1  *float32
	o2  *float32
	n   int64
	s0  float32
	s1  float32
	s2  float32
}

// epfStep0Row3ChArgs 封装EPF Step0单行三通道滤波参数
type epfStep0Row3ChArgs struct {
	p0      [7]*float32
	p1      [7]*float32
	p2      [7]*float32
	inv     *float32
	o0      *float32
	o1      *float32
	o2      *float32
	offsets *[12][2]int64
	n       int64
	s0      float32
	s1      float32
	s2      float32
}

// idctConstF32 保存单精度SIMD一维与二维IDCT所需的全部旋转与Lee乘数常量
type idctConstF32 struct {
	base    [13]float32
	sec16   [8]float32
	s2Sec16 [8]float32
	sec32   [16]float32
	s2Sec32 [16]float32
}

// idctConstF64 保存双精度SIMD一维与二维IDCT所需的全部旋转与Lee乘数常量
type idctConstF64 struct {
	base    [13]float64
	sec16   [8]float64
	s2Sec16 [8]float64
	sec32   [16]float64
	s2Sec32 [16]float64
}

// idctColF32Args 封装单精度SIMD列IDCT与8x8二维IDCT参数
type idctColF32Args struct {
	src         *float32
	dst         *float32
	c           *idctConstF32
	strideBytes int64
	cols        int64
	unscaled    int64
}

// idctColF64Args 封装双精度SIMD列IDCT与8x8二维IDCT参数
type idctColF64Args struct {
	src         *float64
	dst         *float64
	c           *idctConstF64
	strideBytes int64
	cols        int64
	unscaled    int64
}

// xybRowArgs 封装XYB至线性sRGB向量转换参数
type xybRowArgs struct {
	x    *float32
	y    *float32
	b    *float32
	n    int64
	cb   [3]float32
	bias [3]float32
	mat  [9]float32
}

// ycbcrRowArgs 封装YCbCr至RGB向量转换参数
type ycbcrRowArgs struct {
	cb *float32
	y  *float32
	cr *float32
	n  int64
}

// srgbSliceArgs 封装sRGB传递函数SIMD单平面原地转换参数
type srgbSliceArgs struct {
	plane *float32
	n     int64
}

// buildIDCTConstF64 静态构建双精度SIMD IDCT旋转与Lee余弦倒数常量表
// 返回: idctConstF64 填充完成的双精度常量表结构
func buildIDCTConstF64() idctConstF64 {
	var c idctConstF64
	c.base = [13]float64{
		idctCosPi4, idctCosPi8, idctCos3Pi8, idctS2CosPi8, idctS2Cos3P8,
		idctInv2C80, idctInv2C81, idctInv2C82, idctInv2C83,
		idctS2I2C80, idctS2I2C81, idctS2I2C82, idctS2I2C83,
	}
	for k := range 8 {
		v := 0.5 / math.Cos(math.Pi*(float64(k)+0.5)/16.0)
		c.sec16[k] = v
		c.s2Sec16[k] = math.Sqrt2 * v
	}
	for k := range 16 {
		v := 0.5 / math.Cos(math.Pi*(float64(k)+0.5)/32.0)
		c.sec32[k] = v
		c.s2Sec32[k] = math.Sqrt2 * v
	}
	return c
}

// buildIDCTConstF32 由双精度IDCT常量表转换生成单精度SIMD IDCT常量表
// 入参: src 双精度IDCT常量表指针
// 返回: idctConstF32 填充完成的单精度常量表结构
func buildIDCTConstF32(src *idctConstF64) idctConstF32 {
	var c idctConstF32
	for i := range 13 {
		c.base[i] = float32(src.base[i])
	}
	for i := range 8 {
		c.sec16[i] = float32(src.sec16[i])
		c.s2Sec16[i] = float32(src.s2Sec16[i])
	}
	for i := range 16 {
		c.sec32[i] = float32(src.sec32[i])
		c.s2Sec32[i] = float32(src.s2Sec32[i])
	}
	return c
}

// gaborishRowGo 纯Go参考实现，计算已镜像填充行的3x3对称Gaborish卷积
// 入参: args 行指针、长度与归一化卷积权重参数结构体
func gaborishRowGo(args *gaborishRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	rM := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.rM), -4)), n+2)
	r0 := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.r0), -4)), n+2)
	rP := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.rP), -4)), n+2)
	dst := unsafe.Slice(args.dst, n)
	wc, wa, wd := args.wc, args.wa, args.wd
	_ = rM[n+1]
	_ = r0[n+1]
	_ = rP[n+1]
	_ = dst[n-1]
	for x := range n {
		i := x + 1
		adj := (rM[i] + rP[i]) + (r0[i-1] + r0[i+1])
		diag := (rM[i-1] + rM[i+1]) + (rP[i-1] + rP[i+1])
		dst[x] = (wc*r0[i] + wa*adj) + wd*diag
	}
}

// epfSADHorizVert3ChGo 纯Go参考实现，计算三通道单行水平与垂直相邻加权SAD
// 入参: args 源行指针、目标H/V行指针与通道权重参数结构体
func epfSADHorizVert3ChGo(args *epfSADHVArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	p0C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p0C), -4)), n+1)
	p1C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p1C), -4)), n+1)
	p2C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p2C), -4)), n+1)
	hOut := unsafe.Slice(args.h, n)
	s0, s1, s2 := args.s0, args.s1, args.s2
	_ = p0C[n]
	_ = p1C[n]
	_ = p2C[n]
	_ = hOut[n-1]
	if args.v == nil {
		for x := range n {
			i := x + 1
			hOut[x] = (absf32(p0C[i]-p0C[i-1])*s0 + absf32(p1C[i]-p1C[i-1])*s1) + absf32(p2C[i]-p2C[i-1])*s2
		}
		return
	}
	p0M := unsafe.Slice(args.p0M, n)
	p1M := unsafe.Slice(args.p1M, n)
	p2M := unsafe.Slice(args.p2M, n)
	vOut := unsafe.Slice(args.v, n)
	_ = p0M[n-1]
	_ = p1M[n-1]
	_ = p2M[n-1]
	_ = vOut[n-1]
	for x := range n {
		i := x + 1
		c0, c1, c2 := p0C[i], p1C[i], p2C[i]
		hOut[x] = (absf32(c0-p0C[i-1])*s0 + absf32(c1-p1C[i-1])*s1) + absf32(c2-p2C[i-1])*s2
		vOut[x] = (absf32(c0-p0M[x])*s0 + absf32(c1-p1M[x])*s1) + absf32(c2-p2M[x])*s2
	}
}

// epfStep1Row3ChGo 纯Go参考实现，基于预计算水平与垂直加权SAD执行EPF Step1三通道单行滤波
// 入参: args 源行指针、H/V行指针、逆强度表与输出行指针参数结构体
func epfStep1Row3ChGo(args *epfStep1Row3ChArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	p0M := unsafe.Slice(args.p0M, n)
	p0C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p0C), -4)), n+2)
	p0P := unsafe.Slice(args.p0P, n)
	p1M := unsafe.Slice(args.p1M, n)
	p1C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p1C), -4)), n+2)
	p1P := unsafe.Slice(args.p1P, n)
	p2M := unsafe.Slice(args.p2M, n)
	p2C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p2C), -4)), n+2)
	p2P := unsafe.Slice(args.p2P, n)
	hM := unsafe.Slice(args.hM, n+1)
	hC := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.hC), -4)), n+3)
	hP := unsafe.Slice(args.hP, n+1)
	vM := unsafe.Slice(args.vM, n)
	vC := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.vC), -4)), n+2)
	vP1 := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.vP1), -4)), n+2)
	vP2 := unsafe.Slice(args.vP2, n)
	inv := unsafe.Slice(args.inv, n)
	o0 := unsafe.Slice(args.o0, n)
	o1 := unsafe.Slice(args.o1, n)
	o2 := unsafe.Slice(args.o2, n)
	_ = p0M[n-1]
	_ = p0C[n+1]
	_ = p0P[n-1]
	_ = p1M[n-1]
	_ = p1C[n+1]
	_ = p1P[n-1]
	_ = p2M[n-1]
	_ = p2C[n+1]
	_ = p2P[n-1]
	_ = hM[n]
	_ = hC[n+2]
	_ = hP[n]
	_ = vM[n-1]
	_ = vC[n+1]
	_ = vP1[n+1]
	_ = vP2[n-1]
	_ = inv[n-1]
	_ = o0[n-1]
	_ = o1[n-1]
	_ = o2[n-1]
	for x := range n {
		iv := inv[x]
		i := x + 1
		a0, a1, a2 := p0C[i], p1C[i], p2C[i]
		if !(iv < float32(math.MaxFloat32)) {
			o0[x], o1[x], o2[x] = a0, a1, a2
			continue
		}
		sumW := float32(1.0)
		sum0, sum1, sum2 := a0, a1, a2
		dL := ((hC[i] + hC[i-1]) + hC[i+1]) + (hM[x] + hP[x])
		if wt := 1.0 - dL*iv; wt > 0 {
			sumW += wt
			sum0 += p0C[i-1] * wt
			sum1 += p1C[i-1] * wt
			sum2 += p2C[i-1] * wt
		}
		dR := ((hC[i+1] + hC[i]) + hC[i+2]) + (hM[x+1] + hP[x+1])
		if wt := 1.0 - dR*iv; wt > 0 {
			sumW += wt
			sum0 += p0C[i+1] * wt
			sum1 += p1C[i+1] * wt
			sum2 += p2C[i+1] * wt
		}
		dU := ((vC[i] + vC[i-1]) + vC[i+1]) + (vM[x] + vP1[i])
		if wt := 1.0 - dU*iv; wt > 0 {
			sumW += wt
			sum0 += p0M[x] * wt
			sum1 += p1M[x] * wt
			sum2 += p2M[x] * wt
		}
		dD := ((vP1[i] + vP1[i-1]) + vP1[i+1]) + (vC[i] + vP2[x])
		if wt := 1.0 - dD*iv; wt > 0 {
			sumW += wt
			sum0 += p0P[x] * wt
			sum1 += p1P[x] * wt
			sum2 += p2P[x] * wt
		}
		invW := 1.0 / sumW
		o0[x] = sum0 * invW
		o1[x] = sum1 * invW
		o2[x] = sum2 * invW
	}
}

// epfStep2Row3ChGo 纯Go参考实现，执行EPF Step2三通道单行4点单点SAD滤波
// 入参: args 源行指针、逆强度表、通道权重与输出行指针参数结构体
func epfStep2Row3ChGo(args *epfStep2Row3ChArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	p0M := unsafe.Slice(args.p0M, n)
	p0C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p0C), -4)), n+2)
	p0P := unsafe.Slice(args.p0P, n)
	p1M := unsafe.Slice(args.p1M, n)
	p1C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p1C), -4)), n+2)
	p1P := unsafe.Slice(args.p1P, n)
	p2M := unsafe.Slice(args.p2M, n)
	p2C := unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p2C), -4)), n+2)
	p2P := unsafe.Slice(args.p2P, n)
	inv := unsafe.Slice(args.inv, n)
	o0 := unsafe.Slice(args.o0, n)
	o1 := unsafe.Slice(args.o1, n)
	o2 := unsafe.Slice(args.o2, n)
	s0, s1, s2 := args.s0, args.s1, args.s2
	_ = p0M[n-1]
	_ = p0C[n+1]
	_ = p0P[n-1]
	_ = p1M[n-1]
	_ = p1C[n+1]
	_ = p1P[n-1]
	_ = p2M[n-1]
	_ = p2C[n+1]
	_ = p2P[n-1]
	_ = inv[n-1]
	_ = o0[n-1]
	_ = o1[n-1]
	_ = o2[n-1]
	for x := range n {
		iv := inv[x]
		i := x + 1
		a0, a1, a2 := p0C[i], p1C[i], p2C[i]
		if !(iv < float32(math.MaxFloat32)) {
			o0[x], o1[x], o2[x] = a0, a1, a2
			continue
		}
		sumW := float32(1.0)
		sum0, sum1, sum2 := a0, a1, a2
		dL := (absf32(a0-p0C[i-1])*s0 + absf32(a1-p1C[i-1])*s1) + absf32(a2-p2C[i-1])*s2
		if wt := 1.0 - dL*iv; wt > 0 {
			sumW += wt
			sum0 += p0C[i-1] * wt
			sum1 += p1C[i-1] * wt
			sum2 += p2C[i-1] * wt
		}
		dR := (absf32(a0-p0C[i+1])*s0 + absf32(a1-p1C[i+1])*s1) + absf32(a2-p2C[i+1])*s2
		if wt := 1.0 - dR*iv; wt > 0 {
			sumW += wt
			sum0 += p0C[i+1] * wt
			sum1 += p1C[i+1] * wt
			sum2 += p2C[i+1] * wt
		}
		dU := (absf32(a0-p0M[x])*s0 + absf32(a1-p1M[x])*s1) + absf32(a2-p2M[x])*s2
		if wt := 1.0 - dU*iv; wt > 0 {
			sumW += wt
			sum0 += p0M[x] * wt
			sum1 += p1M[x] * wt
			sum2 += p2M[x] * wt
		}
		dD := (absf32(a0-p0P[x])*s0 + absf32(a1-p1P[x])*s1) + absf32(a2-p2P[x])*s2
		if wt := 1.0 - dD*iv; wt > 0 {
			sumW += wt
			sum0 += p0P[x] * wt
			sum1 += p1P[x] * wt
			sum2 += p2P[x] * wt
		}
		invW := 1.0 / sumW
		o0[x] = sum0 * invW
		o1[x] = sum1 * invW
		o2[x] = sum2 * invW
	}
}

// epfStep0Row3ChGo 纯Go参考实现，执行EPF Step0三通道单行12邻域5点十字SAD滤波
// 入参: args 7行源指针表、逆强度表、通道权重与输出行指针参数结构体
func epfStep0Row3ChGo(args *epfStep0Row3ChArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	var p0, p1, p2 [7][]float32
	for r := range 7 {
		p0[r] = unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p0[r]), -12)), n+6)
		p1[r] = unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p1[r]), -12)), n+6)
		p2[r] = unsafe.Slice((*float32)(unsafe.Add(unsafe.Pointer(args.p2[r]), -12)), n+6)
	}
	inv := unsafe.Slice(args.inv, n)
	o0 := unsafe.Slice(args.o0, n)
	o1 := unsafe.Slice(args.o1, n)
	o2 := unsafe.Slice(args.o2, n)
	s0, s1, s2 := args.s0, args.s1, args.s2
	_ = inv[n-1]
	_ = o0[n-1]
	_ = o1[n-1]
	_ = o2[n-1]
	for x := range n {
		iv := inv[x]
		i := x + 3
		a0c, a0l, a0r, a0u, a0d := p0[3][i], p0[3][i-1], p0[3][i+1], p0[2][i], p0[4][i]
		a1c, a1l, a1r, a1u, a1d := p1[3][i], p1[3][i-1], p1[3][i+1], p1[2][i], p1[4][i]
		a2c, a2l, a2r, a2u, a2d := p2[3][i], p2[3][i-1], p2[3][i+1], p2[2][i], p2[4][i]
		if !(iv < float32(math.MaxFloat32)) {
			o0[x], o1[x], o2[x] = a0c, a1c, a2c
			continue
		}
		sumW := float32(1.0)
		sum0, sum1, sum2 := a0c, a1c, a2c
		for k := range 12 {
			ry := int(epfStep0NeighborOffsets[k][0])
			dx := int(epfStep0NeighborOffsets[k][1] >> 2)
			j := i + dx
			d0 := ((absf32(a0c-p0[ry][j]) + absf32(a0l-p0[ry][j-1])) + (absf32(a0r-p0[ry][j+1]) + absf32(a0u-p0[ry-1][j]))) + absf32(a0d-p0[ry+1][j])
			d1 := ((absf32(a1c-p1[ry][j]) + absf32(a1l-p1[ry][j-1])) + (absf32(a1r-p1[ry][j+1]) + absf32(a1u-p1[ry-1][j]))) + absf32(a1d-p1[ry+1][j])
			d2 := ((absf32(a2c-p2[ry][j]) + absf32(a2l-p2[ry][j-1])) + (absf32(a2r-p2[ry][j+1]) + absf32(a2u-p2[ry-1][j]))) + absf32(a2d-p2[ry+1][j])
			dist := (d0*s0 + d1*s1) + d2*s2
			if wt := 1.0 - dist*iv; wt > 0 {
				sumW += wt
				sum0 += p0[ry][j] * wt
				sum1 += p1[ry][j] * wt
				sum2 += p2[ry][j] * wt
			}
		}
		invW := 1.0 / sumW
		o0[x] = sum0 * invW
		o1[x] = sum1 * invW
		o2[x] = sum2 * invW
	}
}

// idct1D8F32 执行单精度8点归一化一维DCT-III逆变换
// 入参: in 长度为8的输入频率系数切片, out 长度为8的输出空间样本切片
func idct1D8F32(in, out []float32) {
	c := &idctSIMDConstF32.base
	x0, x1, x2, x3, x4, x5, x6, x7 := in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7]
	ep0 := x0 + x4
	ep1 := x0 - x4
	eq0 := c[3]*x2 + c[4]*x6
	eq1 := c[4]*x2 - c[3]*x6
	e0 := ep0 + eq0
	e3 := ep0 - eq0
	e1 := ep1 + eq1
	e2 := ep1 - eq1
	u0 := x1
	u1 := x1 + x3
	u2 := x3 + x5
	u3 := x5 + x7
	ot := c[0] * u2
	op0 := u0 + ot
	op1 := u0 - ot
	oq0 := c[1]*u1 + c[2]*u3
	oq1 := c[2]*u1 - c[1]*u3
	o0 := (op0 + oq0) * c[9]
	o3 := (op0 - oq0) * c[12]
	o1 := (op1 + oq1) * c[10]
	o2 := (op1 - oq1) * c[11]
	out[0] = e0 + o0
	out[7] = e0 - o0
	out[1] = e1 + o1
	out[6] = e1 - o1
	out[2] = e2 + o2
	out[5] = e2 - o2
	out[3] = e3 + o3
	out[4] = e3 - o3
}

// idct1D8UnscaledF32 执行单精度8点未归一化一维DCT-III逆变换
// 入参: in 长度为8的输入系数切片, out 长度为8的输出空间样本切片
func idct1D8UnscaledF32(in, out []float32) {
	c := &idctSIMDConstF32.base
	x0, x1, x2, x3, x4, x5, x6, x7 := in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7]
	et := c[0] * x4
	ep0 := x0 + et
	ep1 := x0 - et
	eq0 := c[1]*x2 + c[2]*x6
	eq1 := c[2]*x2 - c[1]*x6
	e0 := ep0 + eq0
	e3 := ep0 - eq0
	e1 := ep1 + eq1
	e2 := ep1 - eq1
	u0 := x1
	u1 := x1 + x3
	u2 := x3 + x5
	u3 := x5 + x7
	ot := c[0] * u2
	op0 := u0 + ot
	op1 := u0 - ot
	oq0 := c[1]*u1 + c[2]*u3
	oq1 := c[2]*u1 - c[1]*u3
	o0 := (op0 + oq0) * c[5]
	o3 := (op0 - oq0) * c[8]
	o1 := (op1 + oq1) * c[6]
	o2 := (op1 - oq1) * c[7]
	out[0] = e0 + o0
	out[7] = e0 - o0
	out[1] = e1 + o1
	out[6] = e1 - o1
	out[2] = e2 + o2
	out[5] = e2 - o2
	out[3] = e3 + o3
	out[4] = e3 - o3
}

// idct1D16F32 执行单精度16点归一化或未归一化一维DCT-III逆变换
// 入参: in 长度为16的输入频率系数切片, out 长度为16的输出空间样本切片, unscaled 为真时执行未归一化版本
func idct1D16F32(in, out []float32, unscaled bool) {
	var ev, od, evOut, odOut [8]float32
	ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], ev[6], ev[7] = in[0], in[2], in[4], in[6], in[8], in[10], in[12], in[14]
	od[0] = in[1]
	od[1] = in[1] + in[3]
	od[2] = in[3] + in[5]
	od[3] = in[5] + in[7]
	od[4] = in[7] + in[9]
	od[5] = in[9] + in[11]
	od[6] = in[11] + in[13]
	od[7] = in[13] + in[15]
	sec := idctSIMDConstF32.s2Sec16[:]
	if unscaled {
		idct1D8UnscaledF32(ev[:], evOut[:])
		sec = idctSIMDConstF32.sec16[:]
	} else {
		idct1D8F32(ev[:], evOut[:])
	}
	idct1D8UnscaledF32(od[:], odOut[:])
	for i := range 8 {
		u := evOut[i]
		v := odOut[i] * sec[i]
		out[i] = u + v
		out[15-i] = u - v
	}
}

// idct1D32F32 执行单精度32点归一化或未归一化一维DCT-III逆变换
// 入参: in 长度为32的输入频率系数切片, out 长度为32的输出空间样本切片, unscaled 为真时执行未归一化版本
func idct1D32F32(in, out []float32, unscaled bool) {
	var ev, od, evOut, odOut [16]float32
	ev[0] = in[0]
	od[0] = in[1]
	for i := 1; i < 16; i++ {
		ev[i] = in[2*i]
		od[i] = in[2*i-1] + in[2*i+1]
	}
	idct1D16F32(ev[:], evOut[:], unscaled)
	idct1D16F32(od[:], odOut[:], true)
	sec := idctSIMDConstF32.s2Sec32[:]
	if unscaled {
		sec = idctSIMDConstF32.sec32[:]
	}
	for i := range 16 {
		u := evOut[i]
		v := odOut[i] * sec[i]
		out[i] = u + v
		out[31-i] = u - v
	}
}

// idct2D8x8F32Go 纯Go参考实现，按JXL转置约定执行单精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F32Go(args *idctColF32Args) {
	coeffs := unsafe.Slice(args.src, 64)
	out := unsafe.Slice(args.dst, 64)
	var tmp [64]float32
	var col, outCol [8]float32
	for c := range 8 {
		for r := range 8 {
			col[r] = coeffs[r*8+c]
		}
		idct1D8F32(col[:], tmp[c*8:c*8+8])
	}
	for c := range 8 {
		for r := range 8 {
			col[r] = tmp[r*8+c]
		}
		idct1D8F32(col[:], outCol[:])
		for r := range 8 {
			out[r*8+c] = outCol[r]
		}
	}
}

// idctCol16F32Go 纯Go参考实现，对单精度矩阵执行16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F32Go(args *idctColF32Args) {
	stride := int(args.strideBytes >> 2)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 16*stride)
	dst := unsafe.Slice(args.dst, 16*stride)
	var col, out [16]float32
	for c := range cols {
		for r := range 16 {
			col[r] = src[r*stride+c]
		}
		idct1D16F32(col[:], out[:], unscaled)
		for r := range 16 {
			dst[r*stride+c] = out[r]
		}
	}
}

// idctCol32F32Go 纯Go参考实现，对单精度矩阵执行32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F32Go(args *idctColF32Args) {
	stride := int(args.strideBytes >> 2)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 32*stride)
	dst := unsafe.Slice(args.dst, 32*stride)
	var col, out [32]float32
	for c := range cols {
		for r := range 32 {
			col[r] = src[r*stride+c]
		}
		idct1D32F32(col[:], out[:], unscaled)
		for r := range 32 {
			dst[r*stride+c] = out[r]
		}
	}
}

// idct2D8x8F64Go 纯Go参考实现，按JXL转置约定执行双精度8x8二维IDCT
// 入参: args 输入输出与常量表参数结构体
func idct2D8x8F64Go(args *idctColF64Args) {
	coeffs := unsafe.Slice(args.src, 64)
	out := unsafe.Slice(args.dst, 64)
	var tmp [64]float64
	var col, outCol [8]float64
	for c := range 8 {
		for r := range 8 {
			col[r] = coeffs[r*8+c]
		}
		idct1D8(col[:], tmp[c*8:c*8+8])
	}
	for c := range 8 {
		for r := range 8 {
			col[r] = tmp[r*8+c]
		}
		idct1D8(col[:], outCol[:])
		for r := range 8 {
			out[r*8+c] = outCol[r]
		}
	}
}

// idctCol16F64Go 纯Go参考实现，对双精度矩阵执行16行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol16F64Go(args *idctColF64Args) {
	stride := int(args.strideBytes >> 3)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 16*stride)
	dst := unsafe.Slice(args.dst, 16*stride)
	var col, out [16]float64
	for c := range cols {
		for r := range 16 {
			col[r] = src[r*stride+c]
		}
		if unscaled {
			idct1D16UnscaledWithSec(col[:], out[:], idctSIMDConstF64.sec16[:])
		} else {
			idct1D16WithSec(col[:], out[:], idctSIMDConstF64.s2Sec16[:])
		}
		for r := range 16 {
			dst[r*stride+c] = out[r]
		}
	}
}

// idctCol32F64Go 纯Go参考实现，对双精度矩阵执行32行逐列IDCT
// 入参: args 源指针、目标指针、常量表、字节步长与列数参数结构体
func idctCol32F64Go(args *idctColF64Args) {
	stride := int(args.strideBytes >> 3)
	cols := int(args.cols)
	if cols <= 0 {
		return
	}
	unscaled := args.unscaled != 0
	src := unsafe.Slice(args.src, 32*stride)
	dst := unsafe.Slice(args.dst, 32*stride)
	var col, out, ev, od, evOut, odOut [32]float64
	for c := range cols {
		for r := range 32 {
			col[r] = src[r*stride+c]
		}
		if !unscaled {
			idct1D32WithSec(col[:], out[:], idctSIMDConstF64.sec16[:], idctSIMDConstF64.s2Sec16[:], idctSIMDConstF64.s2Sec32[:])
		} else {
			ev[0] = col[0]
			od[0] = col[1]
			for i := 1; i < 16; i++ {
				ev[i] = col[2*i]
				od[i] = col[2*i-1] + col[2*i+1]
			}
			idct1D16UnscaledWithSec(ev[:16], evOut[:16], idctSIMDConstF64.sec16[:])
			idct1D16UnscaledWithSec(od[:16], odOut[:16], idctSIMDConstF64.sec16[:])
			for i := range 16 {
				u := evOut[i]
				v := odOut[i] * idctSIMDConstF64.sec32[i]
				out[i] = u + v
				out[31-i] = u - v
			}
		}
		for r := range 32 {
			dst[r*stride+c] = out[r]
		}
	}
}

// xybToLinearSRGBGo 纯Go参考实现，按单精度向量公式就地将XYB三通道切片转换为线性sRGB
// 入参: args 三通道切片指针、长度、偏置与已缩放Opsin逆矩阵参数结构体
func xybToLinearSRGBGo(args *xybRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	xp := unsafe.Slice(args.x, n)
	yp := unsafe.Slice(args.y, n)
	bp := unsafe.Slice(args.b, n)
	cb0, cb1, cb2 := args.cb[0], args.cb[1], args.cb[2]
	b0, b1, b2 := args.bias[0], args.bias[1], args.bias[2]
	m00, m01, m02 := args.mat[0], args.mat[1], args.mat[2]
	m10, m11, m12 := args.mat[3], args.mat[4], args.mat[5]
	m20, m21, m22 := args.mat[6], args.mat[7], args.mat[8]
	_ = xp[n-1]
	_ = yp[n-1]
	_ = bp[n-1]
	for i := range n {
		x := xp[i]
		y := yp[i]
		b := bp[i]
		lg := (y + x) - cb0
		mg := (y - x) - cb1
		sg := b - cb2
		lm := (lg*lg)*lg + b0
		mm := (mg*mg)*mg + b1
		sm := (sg*sg)*sg + b2
		xp[i] = (m00*lm + m01*mm) + m02*sm
		yp[i] = (m10*lm + m11*mm) + m12*sm
		bp[i] = (m20*lm + m21*mm) + m22*sm
	}
}

// ycbcrToRGBGo 纯Go参考实现，按单精度向量公式就地将JXL Cb/Y/Cr切片转换为R/G/B
// 入参: args 三通道切片指针与长度参数结构体
func ycbcrToRGBGo(args *ycbcrRowArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	cb := unsafe.Slice(args.cb, n)
	yp := unsafe.Slice(args.y, n)
	cr := unsafe.Slice(args.cr, n)
	const (
		bias = float32(128.0 / 255.0)
		kRcr = float32(1.402)
		kGcb = float32(0.34413628620102214)
		kGcr = float32(0.71413628620102214)
		kBcb = float32(1.772)
	)
	_ = cb[n-1]
	_ = yp[n-1]
	_ = cr[n-1]
	for i := range n {
		cbv := cb[i]
		yv := yp[i] + bias
		crv := cr[i]
		cb[i] = yv + kRcr*crv
		yp[i] = (yv - kGcb*cbv) - kGcr*crv
		cr[i] = yv + kBcb*cbv
	}
}

// srgbOETFSliceGo 纯Go参考实现，对单精度切片就地执行sRGB光电传递函数转换
// 入参: args 目标单精度切片指针与长度参数结构体
func srgbOETFSliceGo(args *srgbSliceArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	linearToSRGBRange(unsafe.Slice(args.plane, n), getSRGBOETFTable())
}

// srgbEOTFSliceGo 纯Go参考实现，对单精度切片就地执行sRGB电光传递函数转换
// 入参: args 目标单精度切片指针与长度参数结构体
func srgbEOTFSliceGo(args *srgbSliceArgs) {
	n := int(args.n)
	if n <= 0 {
		return
	}
	srgbToLinearRange(unsafe.Slice(args.plane, n), getSRGBEOTFTable())
}
