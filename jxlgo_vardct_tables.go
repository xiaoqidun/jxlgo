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
	"math"
	"math/bits"
	"slices"
	"sync"
)

// dct8x8等常量定义JXL标准支持的27种VarDCT变长块变换类型编号、总数及展开IDCT旋转常量
const (
	dct8x8       = 0
	dctHornuss   = 1
	dct2x2       = 2
	dct4x4       = 3
	dct16x16     = 4
	dct32x32     = 5
	dct16x8      = 6
	dct8x16      = 7
	dct32x8      = 8
	dct8x32      = 9
	dct32x16     = 10
	dct16x32     = 11
	dct4x8       = 12
	dct8x4       = 13
	dctAFV0      = 14
	dctAFV1      = 15
	dctAFV2      = 16
	dctAFV3      = 17
	dct64x64     = 18
	dct64x32     = 19
	dct32x64     = 20
	dct128x128   = 21
	dct128x64    = 22
	dct64x128    = 23
	dct256x256   = 24
	dct256x128   = 25
	dct128x256   = 26
	numDCTType   = 27
	idctCosPi4   = math.Sqrt2 * 0.5
	idctCosPi8   = 0.92387953251128675613
	idctCos3Pi8  = 0.38268343236508977173
	idctS2CosPi8 = math.Sqrt2 * idctCosPi8
	idctS2Cos3P8 = math.Sqrt2 * idctCos3Pi8
	idctInv2C80  = 0.50979557910415916894
	idctInv2C81  = 0.60134488693504528054
	idctInv2C82  = 0.89997622313641570464
	idctInv2C83  = 2.56291544774150617881
	idctS2I2C80  = math.Sqrt2 * idctInv2C80
	idctS2I2C81  = math.Sqrt2 * idctInv2C81
	idctS2I2C82  = math.Sqrt2 * idctInv2C82
	idctS2I2C83  = math.Sqrt2 * idctInv2C83
)

// dctTypes 保存全部27种VarDCT变换类型的静态属性查找表
var dctTypes = [numDCTType]dctTypeInfo{
	dct8x8:     {8, 8, 1, 1, 0, 0, 8, 8, true},
	dctHornuss: {8, 8, 1, 1, 1, 1, 8, 8, false},
	dct2x2:     {8, 8, 1, 1, 2, 1, 8, 8, false},
	dct4x4:     {8, 8, 1, 1, 3, 1, 8, 8, false},
	dct16x16:   {16, 16, 2, 2, 4, 2, 16, 16, true},
	dct32x32:   {32, 32, 4, 4, 5, 3, 32, 32, true},
	dct16x8:    {16, 8, 2, 1, 6, 4, 8, 16, true},
	dct8x16:    {8, 16, 1, 2, 6, 4, 8, 16, true},
	dct32x8:    {32, 8, 4, 1, 7, 5, 8, 32, true},
	dct8x32:    {8, 32, 1, 4, 7, 5, 8, 32, true},
	dct32x16:   {32, 16, 4, 2, 8, 6, 16, 32, true},
	dct16x32:   {16, 32, 2, 4, 8, 6, 16, 32, true},
	dct4x8:     {8, 8, 1, 1, 9, 1, 8, 8, false},
	dct8x4:     {8, 8, 1, 1, 9, 1, 8, 8, false},
	dctAFV0:    {8, 8, 1, 1, 10, 1, 8, 8, false},
	dctAFV1:    {8, 8, 1, 1, 10, 1, 8, 8, false},
	dctAFV2:    {8, 8, 1, 1, 10, 1, 8, 8, false},
	dctAFV3:    {8, 8, 1, 1, 10, 1, 8, 8, false},
	dct64x64:   {64, 64, 8, 8, 11, 7, 64, 64, true},
	dct64x32:   {64, 32, 8, 4, 12, 8, 32, 64, true},
	dct32x64:   {32, 64, 4, 8, 12, 8, 32, 64, true},
	dct128x128: {128, 128, 16, 16, 13, 9, 128, 128, true},
	dct128x64:  {128, 64, 16, 8, 14, 10, 64, 128, true},
	dct64x128:  {64, 128, 8, 16, 14, 10, 64, 128, true},
	dct256x256: {256, 256, 32, 32, 15, 11, 256, 256, true},
	dct256x128: {256, 128, 32, 16, 16, 12, 128, 256, true},
	dct128x256: {128, 256, 16, 32, 16, 12, 128, 256, true},
}

// llfScaleTableF64、llfScaleTableF32与s2Sec64Table静态预建大块LLF缩放表与64点Lee逆余弦缩放表
var (
	llfScaleTableF64 = buildLLFScaleTableF64()
	llfScaleTableF32 = buildLLFScaleTableF32(&llfScaleTableF64)
	s2Sec64Table     = buildS2Sec64Table()
)

// quantMatrixDims 保存17种VarDCT反量化矩阵的行列尺寸表
var quantMatrixDims = [17][2]int{
	{8, 8}, {8, 8}, {8, 8}, {8, 8},
	{16, 16}, {32, 32}, {8, 16}, {8, 32},
	{16, 32}, {8, 8}, {8, 8}, {64, 64},
	{32, 64}, {128, 128}, {64, 128}, {256, 256},
	{128, 256},
}

// orderIDDims 保存13种VarDCT系数扫描顺序组对应的系数矩阵行列尺寸表
var orderIDDims = [13][2]int{
	{8, 8}, {8, 8}, {16, 16}, {32, 32},
	{8, 16}, {8, 32}, {16, 32}, {64, 64},
	{32, 64}, {128, 128}, {64, 128}, {256, 256},
	{128, 256},
}

// naturalCoeffOrderOnce、naturalCoeffOrderCache按扫描顺序组编号细粒度懒初始化并缓存自然低频优先之字形扫描顺序表
var (
	naturalCoeffOrderOnce  [13]sync.Once
	naturalCoeffOrderCache [13][]uint32
)

// afvBasis 保存4x4 AFV非对称变换的16x16正交基矩阵
var afvBasis = [16][16]float64{
	{0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25},
	{0.876902929799142, 0.2206518106944235, -0.10140050393753763, -0.1014005039375375, 0.2206518106944236, -0.10140050393753777, -0.10140050393753772, -0.10140050393753763, -0.10140050393753758, -0.10140050393753769, -0.1014005039375375, -0.10140050393753768, -0.10140050393753768, -0.10140050393753759, -0.10140050393753763, -0.10140050393753741},
	{0.0, 0.0, 0.40670075830260755, 0.44444816619734445, 0.0, 0.0, 0.19574399372042936, 0.2929100136981264, -0.40670075830260716, -0.19574399372042872, 0.0, 0.11379074460448091, -0.44444816619734384, -0.29291001369812636, -0.1137907446044814, 0.0},
	{0.0, 0.0, -0.21255748058288748, 0.3085497062849767, 0.0, 0.4706702258572536, -0.1621205195722993, 0.0, -0.21255748058287047, -0.1621205195722897, -0.47067022585725277, -0.1464291867126764, 0.3085497062849487, 0.0, -0.14642918671266536, 0.4251149611657548},
	{0.0, -0.7071067811865474, 0.0, 0.0, 0.7071067811865476, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
	{-0.4105377591765233, 0.6235485373547691, -0.06435071657946274, -0.06435071657946266, 0.6235485373547694, -0.06435071657946284, -0.0643507165794628, -0.06435071657946274, -0.06435071657946272, -0.06435071657946279, -0.06435071657946266, -0.06435071657946277, -0.06435071657946277, -0.06435071657946273, -0.06435071657946274, -0.0643507165794626},
	{0.0, 0.0, -0.4517556589999482, 0.15854503551840063, 0.0, -0.04038515160822202, 0.0074182263792423875, 0.39351034269210167, -0.45175565899994635, 0.007418226379244351, 0.11074165757309343, 0.08298163094882051, 0.15854503551839705, 0.3935103426921022, 0.0829816309488214, -0.45175565899994796},
	{0.0, 0.0, -0.304684750724869, 0.5112616136591823, 0.0, 0.0, -0.290480129728998, -0.06578701549142804, 0.304684750724884, 0.2904801297290076, 0.0, -0.23889773523344604, -0.5112616136592012, 0.06578701549142545, 0.23889773523345467, 0.0},
	{0.0, 0.0, 0.3017929516615495, 0.25792362796341184, 0.0, 0.16272340142866204, 0.09520022653475037, 0.0, 0.3017929516615503, 0.09520022653475055, -0.16272340142866173, -0.35312385449816297, 0.25792362796341295, 0.0, -0.3531238544981624, -0.6035859033230976},
	{0.0, 0.0, 0.40824829046386274, 0.0, 0.0, 0.0, 0.0, -0.4082482904638628, -0.4082482904638635, 0.0, 0.0, -0.40824829046386296, 0.0, 0.4082482904638634, 0.408248290463863, 0.0},
	{0.0, 0.0, 0.1747866975480809, 0.0812611176717539, 0.0, 0.0, -0.3675398009862027, -0.307882213957909, -0.17478669754808135, 0.3675398009862011, 0.0, 0.4826689115059883, -0.08126111767175039, 0.30788221395790305, -0.48266891150598584, 0.0},
	{0.0, 0.0, -0.21105601049335784, 0.18567180916109802, 0.0, 0.0, 0.49215859013738733, -0.38525013709251915, 0.21105601049335806, -0.49215859013738905, 0.0, 0.17419412659916217, -0.18567180916109904, 0.3852501370925211, -0.1741941265991621, 0.0},
	{0.0, 0.0, -0.14266084808807264, -0.3416446842253372, 0.0, 0.7367497537172237, 0.24627107722075148, -0.08574019035519306, -0.14266084808807344, 0.24627107722075137, 0.14883399227113567, -0.04768680350229251, -0.3416446842253373, -0.08574019035519267, -0.047686803502292804, -0.14266084808807242},
	{0.0, 0.0, -0.13813540350758585, 0.3302282550303788, 0.0, 0.08755115000587084, -0.07946706605909573, -0.4613374887461511, -0.13813540350758294, -0.07946706605910261, 0.49724647109535086, 0.12538059448563663, 0.3302282550303805, -0.4613374887461554, 0.12538059448564315, -0.13813540350758452},
	{0.0, 0.0, -0.17437602599651067, 0.0702790691196284, 0.0, -0.2921026642334881, 0.3623817333531167, 0.0, -0.1743760259965108, 0.36238173335311646, 0.29210266423348785, -0.4326608024727445, 0.07027906911962818, 0.0, -0.4326608024727445, 0.34875205199302267},
	{0.0, 0.0, 0.11354987314994337, -0.07417504595810355, 0.0, 0.19402893032594343, -0.435190496523228, 0.21918684838857466, 0.11354987314994257, -0.4351904965232251, 0.5550443808910661, -0.25468277124066463, -0.07417504595810233, 0.2191868483885728, -0.25468277124066413, 0.1135498731499429},
}

// afvBasisF32 保存4x4 AFV非对称变换的16x16单精度正交基矩阵
var afvBasisF32 = buildAFVBasisF32()

// quantSeqA、quantSeqB、quantSeqC、defaultDCT4x4Params、defaultDCT4x8Params保存VarDCT默认反量化矩阵的共享频带衰减序列与子块基准参数
var (
	quantSeqA           = []float64{-1.025, -0.78, -0.65012, -0.19041574084286472, -0.20819395464, -0.421064, -0.32733845535848671}
	quantSeqB           = []float64{-0.3041958212306401, -0.3633036457487539, -0.35660379990111464, -0.3443074455424403, -0.33699592683512467, -0.30180866526242109, -0.27321683125358037}
	quantSeqC           = []float64{-1.2, -1.2, -0.8, -0.7, -0.7, -0.4, -0.5}
	defaultDCT4x4Params = [3][]float64{
		{2200, 0, 0, 0},
		{392, 0, 0, 0},
		{112, -0.25, -0.25, -0.5},
	}
	defaultDCT4x8Params = [3][]float64{
		{2198.050556016380522, -0.96269623020744692, -0.76194253026666783, -0.6551140670773547},
		{764.3655248643528689, -0.92630200888366945, -0.9675229603596517, -0.27845290869168118},
		{527.1075735875422228, -1.4594385811273854, -1.450082094097871593, -1.5843722511996204},
	}
)

// leeInv2CosOnce、leeInv2CosCache与leeS2Inv2CosCache按长度指数细粒度懒初始化并缓存Lee蝶形旋转因子表
var (
	leeInv2CosOnce    [9]sync.Once
	leeInv2CosCache   [9][]float64
	leeS2Inv2CosCache [9][]float64
)

// fdctLargeLeeOnce与fdctLargeLeeTab控制大尺寸正向DCT Lee分解表的懒初始化
var (
	fdctLargeLeeOnce sync.Once
	fdctLargeLeeTab  *fdctLargeLeeTables
)

// dctTypeInfo 描述单个VarDCT变换类型的像素尺寸、覆盖8x8块数、量化表索引、扫描顺序编号与系数布局
type dctTypeInfo struct {
	rows       int
	cols       int
	coveredY   int
	coveredX   int
	quantIdx   int
	orderID    int
	coeffRows  int
	coeffCols  int
	isLargeDCT bool
}

// fdctLargeLeeTables 保存64、128与256点双精度正向DCT的Lee分解旋转缩放表
type fdctLargeLeeTables struct {
	sec64        [32]float64
	s2Sec64Div64 [32]float64
	sec128       [64]float64
	s2Sec128Div  [64]float64
	sec256       [128]float64
	s2Sec256Div  [128]float64
}

// buildAFVBasisF32 从双精度afvBasis生成单精度正交基矩阵供单精度快路复用
// 返回: [16][16]float32 单精度正交基矩阵
func buildAFVBasisF32() [16][16]float32 {
	var out [16][16]float32
	for j := range 16 {
		for k := range 16 {
			out[j][k] = float32(afvBasis[j][k])
		}
	}
	return out
}

// buildLLFScaleTableF64 静态预计算6种大尺寸DCT块对应的LLF余弦乘积缩放查找表
// 返回: [6][32]float64 按尺寸对数偏移索引的双精度缩放表
func buildLLFScaleTableF64() [6][32]float64 {
	var t [6][32]float64
	for p := range 6 {
		b := 8 << p
		bf := float64(b)
		limit := b / 8
		t[p][0] = 1.0
		for c := 1; c < limit; c++ {
			cf := float64(c)
			inv := math.Cos(cf*math.Pi/(2.0*bf)) * math.Cos(cf*math.Pi/bf) * math.Cos(2.0*cf*math.Pi/bf)
			t[p][c] = 1.0 / inv
		}
	}
	return t
}

// buildLLFScaleTableF32 由双精度LLF缩放表转换生成单精度LLF缩放表
// 入参: src 双精度LLF缩放表指针
// 返回: [6][32]float32 按尺寸对数偏移索引的单精度缩放表
func buildLLFScaleTableF32(src *[6][32]float64) [6][32]float32 {
	var t [6][32]float32
	for p := range 6 {
		for c := range 32 {
			t[p][c] = float32(src[p][c])
		}
	}
	return t
}

// buildS2Sec64Table 静态预计算64点归一化Lee IDCT所需的sqrt(2)/(2*cos)表
// 返回: [32]float64 长度为32的双精度系数表
func buildS2Sec64Table() [32]float64 {
	var t [32]float64
	for k := range 32 {
		t[k] = math.Sqrt2 * 0.5 / math.Cos(math.Pi*(float64(k)+0.5)/64.0)
	}
	return t
}

// naturalCoeffOrder 按扫描顺序组编号懒初始化并返回自然低频优先之字形扫描顺序表
// 入参: id 系数扫描顺序组编号（0至12）
// 返回: []uint32 对应尺寸的自然扫描索引表
func naturalCoeffOrder(id int) []uint32 {
	naturalCoeffOrderOnce[id].Do(func() {
		bh := orderIDDims[id][0]
		bw := orderIDDims[id][1]
		cx := bw / 8
		cy := bh / 8
		maxC := max(cx, cy)
		type entry struct {
			idx  uint32
			key1 int
			key2 int
		}
		out := make([]uint32, 0, bw*bh)
		for y := range cy {
			for x := range cx {
				out = append(out, uint32(y*bw+x))
			}
		}
		hf := make([]entry, 0, bw*bh-cx*cy)
		for y := range bh {
			for x := range bw {
				if x < cx && y < cy {
					continue
				}
				sx := x * maxC / cx
				sy := y * maxC / cy
				k1 := sx + sy
				k2 := sx - sy
				if k1&1 == 1 {
					k2 = -k2
				}
				hf = append(hf, entry{idx: uint32(y*bw + x), key1: k1, key2: k2})
			}
		}
		slices.SortFunc(hf, func(a, b entry) int {
			if a.key1 != b.key1 {
				return a.key1 - b.key1
			}
			return a.key2 - b.key2
		})
		for _, e := range hf {
			out = append(out, e.idx)
		}
		naturalCoeffOrderCache[id] = out
	})
	return naturalCoeffOrderCache[id]
}

// getLeeInv2Cos 按2的幂指数懒初始化并返回Lee分治DCT/IDCT使用的预计算1/(2*cos)与sqrt2/(2*cos)旋转因子表
// 入参: p 变换长度对应的二进制指数（1至8）
// 返回: []float64 1/(2*cos)表, []float64 sqrt2/(2*cos)表
func getLeeInv2Cos(p int) ([]float64, []float64) {
	leeInv2CosOnce[p].Do(func() {
		n := 1 << p
		half := n >> 1
		t := make([]float64, half)
		t2 := make([]float64, half)
		invN := math.Pi / float64(n)
		for i := range half {
			v := 1.0 / (2.0 * math.Cos((float64(i)+0.5)*invN))
			t[i] = v
			t2[i] = math.Sqrt2 * v
		}
		leeInv2CosCache[p] = t
		leeS2Inv2CosCache[p] = t2
	})
	return leeInv2CosCache[p], leeS2Inv2CosCache[p]
}

// log2Pow2 计算2的整数次幂对应的以2为底对数指数
// 入参: n 2的整数次幂正整数
// 返回: int 对应的二进制指数
func log2Pow2(n int) int {
	p := 0
	for (1 << p) < n {
		p++
	}
	return p
}

// dct1D 执行归一化一维DCT-II正向变换
// 入参: in 输入样本切片, out 输出系数切片, n 变换长度（2的整数次幂）
func dct1D(in, out []float64, n int) {
	switch n {
	case 1:
		out[0] = in[0]
		return
	case 2:
		a, b := in[0], in[1]
		out[0] = (a + b) * 0.5
		out[1] = (a - b) * 0.5
		return
	case 4:
		fdct1D4(in, out)
		return
	case 8:
		fdct1D8(in, out)
		return
	case 16:
		fdct1D16F64(in, out, false)
		return
	case 32:
		fdct1D32F64(in, out, false)
		return
	}
	var scratch [1024]float64
	dct1DFast(in, out, scratch[:], n, log2Pow2(n))
	invN := 1.0 / float64(n)
	out[0] *= invN
	scale := math.Sqrt2 * invN
	for k := 1; k < n; k++ {
		out[k] *= scale
	}
}

// dct1DFast 基于预计算旋转因子的Lee分治算法递归执行未归一化一维快速DCT-II正向变换
// 入参: in 输入样本切片, out 输出系数切片, tmp 递归临时工作缓冲, n 变换长度, p 变换长度二进制指数
func dct1DFast(in, out, tmp []float64, n, p int) {
	if n == 8 {
		fdct1D8Unscaled(in, out)
		return
	}
	if n == 1 {
		out[0] = in[0]
		return
	}
	half := n >> 1
	ev := tmp[:half]
	od := tmp[half:n]
	nextTmp := tmp[n:]
	sec, _ := getLeeInv2Cos(p)
	for i := range half {
		a := in[i]
		b := in[n-1-i]
		ev[i] = a + b
		od[i] = (a - b) * sec[i]
	}
	evOut := nextTmp[:half]
	odOut := nextTmp[half:n]
	dct1DFast(ev, evOut, nextTmp[n:], half, p-1)
	dct1DFast(od, odOut, nextTmp[n:], half, p-1)
	for i := range half - 1 {
		out[2*i] = evOut[i]
		out[2*i+1] = odOut[i] + odOut[i+1]
	}
	out[n-2] = evOut[half-1]
	out[n-1] = odOut[half-1]
}

// idct1D4 执行展开的4点归一化一维DCT-III逆向变换
// 入参: in 长度为4的输入频率系数切片, out 长度为4的输出空间样本切片
func idct1D4(in, out []float64) {
	x0, x1, x2, x3 := in[0], in[1], in[2], in[3]
	e0 := x0 + x2
	e1 := x0 - x2
	o0 := idctS2CosPi8*x1 + idctS2Cos3P8*x3
	o1 := idctS2Cos3P8*x1 - idctS2CosPi8*x3
	out[0] = e0 + o0
	out[3] = e0 - o0
	out[1] = e1 + o1
	out[2] = e1 - o1
}

// idct1D8 执行展开的8点归一化一维DCT-III逆向变换
// 入参: in 长度为8的输入频率系数切片, out 长度为8的输出空间样本切片
func idct1D8(in, out []float64) {
	x0, x1, x2, x3, x4, x5, x6, x7 := in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7]
	ep0 := x0 + x4
	ep1 := x0 - x4
	eq0 := idctS2CosPi8*x2 + idctS2Cos3P8*x6
	eq1 := idctS2Cos3P8*x2 - idctS2CosPi8*x6
	e0 := ep0 + eq0
	e3 := ep0 - eq0
	e1 := ep1 + eq1
	e2 := ep1 - eq1
	u0 := x1
	u1 := x1 + x3
	u2 := x3 + x5
	u3 := x5 + x7
	ot := idctCosPi4 * u2
	op0 := u0 + ot
	op1 := u0 - ot
	oq0 := idctCosPi8*u1 + idctCos3Pi8*u3
	oq1 := idctCos3Pi8*u1 - idctCosPi8*u3
	o0 := (op0 + oq0) * idctS2I2C80
	o3 := (op0 - oq0) * idctS2I2C83
	o1 := (op1 + oq1) * idctS2I2C81
	o2 := (op1 - oq1) * idctS2I2C82
	out[0] = e0 + o0
	out[7] = e0 - o0
	out[1] = e1 + o1
	out[6] = e1 - o1
	out[2] = e2 + o2
	out[5] = e2 - o2
	out[3] = e3 + o3
	out[4] = e3 - o3
}

// idct1D8Unscaled 执行展开的8点未归一化一维DCT-III逆向变换，作为快速Lee递归基例
// 入参: in 长度为8的已加权输入系数切片, out 长度为8的输出空间样本切片
func idct1D8Unscaled(in, out []float64) {
	x0, x1, x2, x3, x4, x5, x6, x7 := in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7]
	et := idctCosPi4 * x4
	ep0 := x0 + et
	ep1 := x0 - et
	eq0 := idctCosPi8*x2 + idctCos3Pi8*x6
	eq1 := idctCos3Pi8*x2 - idctCosPi8*x6
	e0 := ep0 + eq0
	e3 := ep0 - eq0
	e1 := ep1 + eq1
	e2 := ep1 - eq1
	u0 := x1
	u1 := x1 + x3
	u2 := x3 + x5
	u3 := x5 + x7
	ot := idctCosPi4 * u2
	op0 := u0 + ot
	op1 := u0 - ot
	oq0 := idctCosPi8*u1 + idctCos3Pi8*u3
	oq1 := idctCos3Pi8*u1 - idctCosPi8*u3
	o0 := (op0 + oq0) * idctInv2C80
	o3 := (op0 - oq0) * idctInv2C83
	o1 := (op1 + oq1) * idctInv2C81
	o2 := (op1 - oq1) * idctInv2C82
	out[0] = e0 + o0
	out[7] = e0 - o0
	out[1] = e1 + o1
	out[6] = e1 - o1
	out[2] = e2 + o2
	out[5] = e2 - o2
	out[3] = e3 + o3
	out[4] = e3 - o3
}

// idct1D16WithSec 执行展开的16点归一化一维DCT-III逆向变换
// 入参: in 长度为16的输入频率系数切片, out 长度为16的输出空间样本切片, s2Sec16 预计算sqrt2/(2*cos)表
func idct1D16WithSec(in, out, s2Sec16 []float64) {
	var ev, od, evOut, odOut [8]float64
	ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], ev[6], ev[7] = in[0], in[2], in[4], in[6], in[8], in[10], in[12], in[14]
	od[0] = in[1]
	od[1] = in[1] + in[3]
	od[2] = in[3] + in[5]
	od[3] = in[5] + in[7]
	od[4] = in[7] + in[9]
	od[5] = in[9] + in[11]
	od[6] = in[11] + in[13]
	od[7] = in[13] + in[15]
	idct1D8(ev[:], evOut[:])
	idct1D8Unscaled(od[:], odOut[:])
	_ = out[15]
	_ = s2Sec16[7]
	for i := range 8 {
		u := evOut[i]
		v := odOut[i] * s2Sec16[i]
		out[i] = u + v
		out[15-i] = u - v
	}
}

// idct1D16UnscaledWithSec 执行展开的16点未归一化一维DCT-III逆向变换
// 入参: in 长度为16的已加权输入系数切片, out 长度为16的输出空间样本切片, sec16 预计算1/(2*cos)表
func idct1D16UnscaledWithSec(in, out, sec16 []float64) {
	var ev, od, evOut, odOut [8]float64
	ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], ev[6], ev[7] = in[0], in[2], in[4], in[6], in[8], in[10], in[12], in[14]
	od[0] = in[1]
	od[1] = in[1] + in[3]
	od[2] = in[3] + in[5]
	od[3] = in[5] + in[7]
	od[4] = in[7] + in[9]
	od[5] = in[9] + in[11]
	od[6] = in[11] + in[13]
	od[7] = in[13] + in[15]
	idct1D8Unscaled(ev[:], evOut[:])
	idct1D8Unscaled(od[:], odOut[:])
	_ = out[15]
	_ = sec16[7]
	for i := range 8 {
		u := evOut[i]
		v := odOut[i] * sec16[i]
		out[i] = u + v
		out[15-i] = u - v
	}
}

// idct1D32WithSec 执行展开的32点归一化一维DCT-III逆向变换
// 入参: in 长度为32的输入频率系数切片, out 长度为32的输出空间样本切片, sec16 16点1/(2*cos)表, s2Sec16 16点sqrt2/(2*cos)表, s2Sec32 32点sqrt2/(2*cos)表
func idct1D32WithSec(in, out, sec16, s2Sec16, s2Sec32 []float64) {
	var ev, od, evOut, odOut [16]float64
	ev[0] = in[0]
	od[0] = in[1]
	for i := 1; i < 16; i++ {
		ev[i] = in[2*i]
		od[i] = in[2*i-1] + in[2*i+1]
	}
	idct1D16WithSec(ev[:], evOut[:], s2Sec16)
	idct1D16UnscaledWithSec(od[:], odOut[:], sec16)
	_ = out[31]
	_ = s2Sec32[15]
	for i := range 16 {
		u := evOut[i]
		v := odOut[i] * s2Sec32[i]
		out[i] = u + v
		out[31-i] = u - v
	}
}

// idct1DFast 基于预计算旋转因子的Lee分治算法递归执行一维快速IDCT逆向变换
// 入参: in 已加权输入系数切片, out 输出空间样本切片, tmp 递归临时工作缓冲, n 变换长度, p 变换长度二进制指数, secs 预先获取的旋转因子表数组
func idct1DFast(in, out, tmp []float64, n, p int, secs *[9][]float64) {
	if n == 16 {
		idct1D16UnscaledWithSec(in, out, secs[4])
		return
	}
	if n == 8 {
		idct1D8Unscaled(in, out)
		return
	}
	if n == 1 {
		out[0] = in[0]
		return
	}
	half := n >> 1
	ev := tmp[:half]
	od := tmp[half:n]
	nextTmp := tmp[n:]
	ev[0] = in[0]
	od[0] = in[1]
	for i := 1; i < half; i++ {
		ev[i] = in[2*i]
		od[i] = in[2*i-1] + in[2*i+1]
	}
	evOut := nextTmp[:half]
	odOut := nextTmp[half:n]
	idct1DFast(ev, evOut, nextTmp[n:], half, p-1, secs)
	idct1DFast(od, odOut, nextTmp[n:], half, p-1, secs)
	sec := secs[p]
	_ = out[n-1]
	_ = sec[half-1]
	for i := range half {
		u := evOut[i]
		v := odOut[i] * sec[i]
		out[i] = u + v
		out[n-1-i] = u - v
	}
}

// transposeMatrix 将行主序二维矩阵转置写入目标切片
// 入参: src 源矩阵切片, dst 转置目标矩阵切片, rows 源矩阵行数, cols 源矩阵列数
func transposeMatrix(src, dst []float64, rows, cols int) {
	for r := range rows {
		rOff := r * cols
		for c := range cols {
			dst[c*rows+r] = src[rOff+c]
		}
	}
}

// getFDCTLargeLeeTables 懒初始化并返回64、128与256点正向DCT Lee分解表
// 返回: *fdctLargeLeeTables 只读旋转缩放表指针
func getFDCTLargeLeeTables() *fdctLargeLeeTables {
	fdctLargeLeeOnce.Do(func() {
		t := &fdctLargeLeeTables{}
		for k := range 32 {
			v := 0.5 / math.Cos(math.Pi*(float64(k)+0.5)/64.0)
			t.sec64[k] = v
			t.s2Sec64Div64[k] = math.Sqrt2 * v * (1.0 / 64.0)
		}
		for k := range 64 {
			v := 0.5 / math.Cos(math.Pi*(float64(k)+0.5)/128.0)
			t.sec128[k] = v
			t.s2Sec128Div[k] = math.Sqrt2 * v * (1.0 / 128.0)
		}
		for k := range 128 {
			v := 0.5 / math.Cos(math.Pi*(float64(k)+0.5)/256.0)
			t.sec256[k] = v
			t.s2Sec256Div[k] = math.Sqrt2 * v * (1.0 / 256.0)
		}
		fdctLargeLeeTab = t
	})
	return fdctLargeLeeTab
}

// fdctCol64F64 基于SIMD Lee分解与32点双精度列正向DCT执行64行逐列正向DCT
// 入参: src 64xcols源矩阵, dst 64xcols目标矩阵, work 长度至少为64*cols的临时缓冲, cols 列数, unscaled 为真时执行未归一化版本
func fdctCol64F64(src, dst, work []float64, cols int, unscaled bool) {
	tab := getFDCTLargeLeeTables()
	half := 32 * cols
	ev := work[:half]
	od := work[half : 2*half]
	secPtr := &tab.s2Sec64Div64[0]
	var unsc int64
	if unscaled {
		secPtr = &tab.sec64[0]
		unsc = 1
	}
	spArgs := fdctLeeSplitF64Args{src: &src[0], ev: &ev[0], od: &od[0], sec: secPtr, half: 32, cols: int64(cols), unscaled: unsc}
	fdctLeeSplitF64SIMD(&spArgs)
	strideBytes := int64(cols) * 8
	evArgs := fdctColF64Args{src: &ev[0], dst: &ev[0], c: &fdctSIMDConstF64, strideBytes: strideBytes, cols: int64(cols), unscaled: unsc}
	odArgs := fdctColF64Args{src: &od[0], dst: &od[0], c: &fdctSIMDConstF64, strideBytes: strideBytes, cols: int64(cols), unscaled: 1}
	fdctCol32F64SIMD(&evArgs)
	fdctCol32F64SIMD(&odArgs)
	mgArgs := fdctLeeMergeF64Args{ev: &ev[0], od: &od[0], dst: &dst[0], half: 32, cols: int64(cols)}
	fdctLeeMergeF64SIMD(&mgArgs)
}

// fdctCol128F64 基于SIMD Lee分解与64点列正向DCT执行128行逐列正向DCT
// 入参: src 128xcols源矩阵, dst 128xcols目标矩阵, work 长度至少为192*cols的临时缓冲, cols 列数, unscaled 为真时执行未归一化版本
func fdctCol128F64(src, dst, work []float64, cols int, unscaled bool) {
	tab := getFDCTLargeLeeTables()
	half := 64 * cols
	ev := work[:half]
	od := work[half : 2*half]
	subWork := work[2*half : 3*half]
	secPtr := &tab.s2Sec128Div[0]
	var unsc int64
	if unscaled {
		secPtr = &tab.sec128[0]
		unsc = 1
	}
	spArgs := fdctLeeSplitF64Args{src: &src[0], ev: &ev[0], od: &od[0], sec: secPtr, half: 64, cols: int64(cols), unscaled: unsc}
	fdctLeeSplitF64SIMD(&spArgs)
	fdctCol64F64(ev, ev, subWork, cols, unscaled)
	fdctCol64F64(od, od, subWork, cols, true)
	mgArgs := fdctLeeMergeF64Args{ev: &ev[0], od: &od[0], dst: &dst[0], half: 64, cols: int64(cols)}
	fdctLeeMergeF64SIMD(&mgArgs)
}

// fdctCol256F64 基于SIMD Lee分解与128点列正向DCT执行256行逐列正向DCT
// 入参: src 256xcols源矩阵, dst 256xcols目标矩阵, work 长度至少为448*cols的临时缓冲, cols 列数
func fdctCol256F64(src, dst, work []float64, cols int) {
	tab := getFDCTLargeLeeTables()
	half := 128 * cols
	ev := work[:half]
	od := work[half : 2*half]
	subWork := work[2*half : 2*half+192*cols]
	spArgs := fdctLeeSplitF64Args{src: &src[0], ev: &ev[0], od: &od[0], sec: &tab.s2Sec256Div[0], half: 128, cols: int64(cols)}
	fdctLeeSplitF64SIMD(&spArgs)
	fdctCol128F64(ev, ev, subWork, cols, false)
	fdctCol128F64(od, od, subWork, cols, true)
	mgArgs := fdctLeeMergeF64Args{ev: &ev[0], od: &od[0], dst: &dst[0], half: 128, cols: int64(cols)}
	fdctLeeMergeF64SIMD(&mgArgs)
}

// columnDCT 对二维矩阵的每一列独立执行一维正向DCT变换，4至256行全尺寸分发至SIMD列内核
// 入参: src 源矩阵切片, dst 输出矩阵切片, rows 矩阵行数, cols 矩阵列数, work 可选复用的大尺寸临时工作缓冲
func columnDCT(src, dst []float64, rows, cols int, work []float64) {
	if cols > 0 && (cols&1) == 0 {
		strideBytes := int64(cols) * 8
		switch rows {
		case 4:
			a := fdctColF64Args{src: &src[0], dst: &dst[0], c: &fdctSIMDConstF64, strideBytes: strideBytes, cols: int64(cols)}
			fdctCol4F64SIMD(&a)
			return
		case 8:
			a := fdctColF64Args{src: &src[0], dst: &dst[0], c: &fdctSIMDConstF64, strideBytes: strideBytes, cols: int64(cols)}
			fdctCol8F64SIMD(&a)
			return
		case 16:
			a := fdctColF64Args{src: &src[0], dst: &dst[0], c: &fdctSIMDConstF64, strideBytes: strideBytes, cols: int64(cols)}
			fdctCol16F64SIMD(&a)
			return
		case 32:
			a := fdctColF64Args{src: &src[0], dst: &dst[0], c: &fdctSIMDConstF64, strideBytes: strideBytes, cols: int64(cols)}
			fdctCol32F64SIMD(&a)
			return
		case 64:
			if len(work) < 64*cols {
				work = make([]float64, 64*cols)
			}
			fdctCol64F64(src, dst, work, cols, false)
			return
		case 128:
			if len(work) < 192*cols {
				work = make([]float64, 192*cols)
			}
			fdctCol128F64(src, dst, work, cols, false)
			return
		case 256:
			if len(work) < 448*cols {
				work = make([]float64, 448*cols)
			}
			fdctCol256F64(src, dst, work, cols)
			return
		}
	}
	var inCol, outCol [256]float64
	for c := range cols {
		for r := range rows {
			inCol[r] = src[r*cols+c]
		}
		dct1D(inCol[:rows], outCol[:rows], rows)
		for r := range rows {
			dst[r*cols+c] = outCol[r]
		}
	}
}

// columnIDCT 对二维矩阵的每一列独立执行一维逆向IDCT变换，复用旋转因子与工作缓冲并跳过全零与纯直流列
// 入参: src 源系数矩阵切片, dst 输出样本矩阵切片, rows 矩阵行数, cols 矩阵列数
func columnIDCT(src, dst []float64, rows, cols int) {
	switch rows {
	case 1:
		copy(dst[:cols], src[:cols])
		return
	case 2:
		for c := range cols {
			a, b := src[c], src[cols+c]
			dst[c] = a + b
			dst[cols+c] = a - b
		}
		return
	case 4:
		var inCol, outCol [4]float64
		for c := range cols {
			x0, x1, x2, x3 := src[c], src[cols+c], src[2*cols+c], src[3*cols+c]
			if x1 == 0 && x2 == 0 && x3 == 0 {
				dst[c], dst[cols+c], dst[2*cols+c], dst[3*cols+c] = x0, x0, x0, x0
				continue
			}
			inCol[0], inCol[1], inCol[2], inCol[3] = x0, x1, x2, x3
			idct1D4(inCol[:], outCol[:])
			dst[c], dst[cols+c], dst[2*cols+c], dst[3*cols+c] = outCol[0], outCol[1], outCol[2], outCol[3]
		}
		return
	case 8:
		var inCol, outCol [8]float64
		for c := range cols {
			dc := src[c]
			inCol[0] = dc
			anyAC := false
			for r := 1; r < 8; r++ {
				v := src[r*cols+c]
				inCol[r] = v
				if v != 0 {
					anyAC = true
				}
			}
			if !anyAC {
				for r := range 8 {
					dst[r*cols+c] = dc
				}
				continue
			}
			idct1D8(inCol[:], outCol[:])
			for r := range 8 {
				dst[r*cols+c] = outCol[r]
			}
		}
		return
	case 16:
		_, s2Sec16 := getLeeInv2Cos(4)
		var inCol, outCol [16]float64
		for c := range cols {
			dc := src[c]
			inCol[0] = dc
			anyAC := false
			for r := 1; r < 16; r++ {
				v := src[r*cols+c]
				inCol[r] = v
				if v != 0 {
					anyAC = true
				}
			}
			if !anyAC {
				for r := range 16 {
					dst[r*cols+c] = dc
				}
				continue
			}
			idct1D16WithSec(inCol[:], outCol[:], s2Sec16)
			for r := range 16 {
				dst[r*cols+c] = outCol[r]
			}
		}
		return
	case 32:
		sec16, s2Sec16 := getLeeInv2Cos(4)
		_, s2Sec32 := getLeeInv2Cos(5)
		var inCol, outCol [32]float64
		for c := range cols {
			dc := src[c]
			inCol[0] = dc
			anyAC := false
			for r := 1; r < 32; r++ {
				v := src[r*cols+c]
				inCol[r] = v
				if v != 0 {
					anyAC = true
				}
			}
			if !anyAC {
				for r := range 32 {
					dst[r*cols+c] = dc
				}
				continue
			}
			idct1D32WithSec(inCol[:], outCol[:], sec16, s2Sec16, s2Sec32)
			for r := range 32 {
				dst[r*cols+c] = outCol[r]
			}
		}
		return
	}
	p := log2Pow2(rows)
	var secs [9][]float64
	for k := 4; k <= p; k++ {
		secs[k], _ = getLeeInv2Cos(k)
	}
	var scaled, outCol [256]float64
	var scratch [1024]float64
	for c := range cols {
		dc := src[c]
		scaled[0] = dc
		anyAC := false
		for r := 1; r < rows; r++ {
			v := src[r*cols+c]
			scaled[r] = math.Sqrt2 * v
			if v != 0 {
				anyAC = true
			}
		}
		if !anyAC {
			for r := range rows {
				dst[r*cols+c] = dc
			}
			continue
		}
		idct1DFast(scaled[:rows], outCol[:rows], scratch[:], rows, p, &secs)
		for r := range rows {
			dst[r*cols+c] = outCol[r]
		}
	}
}

// columnIDCTTranspose 对二维矩阵的每一列执行一维逆向IDCT并将结果直接转置写入目标矩阵
// 入参: src 源系数矩阵切片, dst 转置输出矩阵切片（维度为cols x rows）, rows 源矩阵行数, cols 源矩阵列数
func columnIDCTTranspose(src, dst []float64, rows, cols int) {
	switch rows {
	case 1:
		copy(dst[:cols], src[:cols])
		return
	case 2:
		for c := range cols {
			a, b := src[c], src[cols+c]
			dRow := dst[c*2 : c*2+2]
			dRow[0] = a + b
			dRow[1] = a - b
		}
		return
	case 4:
		var inCol [4]float64
		for c := range cols {
			dRow := dst[c*4 : c*4+4]
			x0, x1, x2, x3 := src[c], src[cols+c], src[2*cols+c], src[3*cols+c]
			if x1 == 0 && x2 == 0 && x3 == 0 {
				dRow[0], dRow[1], dRow[2], dRow[3] = x0, x0, x0, x0
				continue
			}
			inCol[0], inCol[1], inCol[2], inCol[3] = x0, x1, x2, x3
			idct1D4(inCol[:], dRow)
		}
		return
	case 8:
		var inCol [8]float64
		for c := range cols {
			dc := src[c]
			inCol[0] = dc
			anyAC := false
			for r := 1; r < 8; r++ {
				v := src[r*cols+c]
				inCol[r] = v
				if v != 0 {
					anyAC = true
				}
			}
			dRow := dst[c*8 : c*8+8]
			if !anyAC {
				for r := range 8 {
					dRow[r] = dc
				}
				continue
			}
			idct1D8(inCol[:], dRow)
		}
		return
	case 16:
		_, s2Sec16 := getLeeInv2Cos(4)
		var inCol [16]float64
		for c := range cols {
			dc := src[c]
			inCol[0] = dc
			anyAC := false
			for r := 1; r < 16; r++ {
				v := src[r*cols+c]
				inCol[r] = v
				if v != 0 {
					anyAC = true
				}
			}
			dRow := dst[c*16 : c*16+16]
			if !anyAC {
				for r := range 16 {
					dRow[r] = dc
				}
				continue
			}
			idct1D16WithSec(inCol[:], dRow, s2Sec16)
		}
		return
	case 32:
		sec16, s2Sec16 := getLeeInv2Cos(4)
		_, s2Sec32 := getLeeInv2Cos(5)
		var inCol [32]float64
		for c := range cols {
			dc := src[c]
			inCol[0] = dc
			anyAC := false
			for r := 1; r < 32; r++ {
				v := src[r*cols+c]
				inCol[r] = v
				if v != 0 {
					anyAC = true
				}
			}
			dRow := dst[c*32 : c*32+32]
			if !anyAC {
				for r := range 32 {
					dRow[r] = dc
				}
				continue
			}
			idct1D32WithSec(inCol[:], dRow, sec16, s2Sec16, s2Sec32)
		}
		return
	}
	p := log2Pow2(rows)
	var secs [9][]float64
	for k := 4; k <= p; k++ {
		secs[k], _ = getLeeInv2Cos(k)
	}
	var scaled [256]float64
	var scratch [1024]float64
	for c := range cols {
		dc := src[c]
		scaled[0] = dc
		anyAC := false
		for r := 1; r < rows; r++ {
			v := src[r*cols+c]
			scaled[r] = math.Sqrt2 * v
			if v != 0 {
				anyAC = true
			}
		}
		dRow := dst[c*rows : (c+1)*rows]
		if !anyAC {
			for r := range rows {
				dRow[r] = dc
			}
			continue
		}
		idct1DFast(scaled[:rows], dRow, scratch[:], rows, p, &secs)
	}
}

// dct2DInto 按JXL约定方向对二维样本块执行可分离二维正向DCT变换并写入目标切片
// 入参: samples 行主序输入样本块, out 输出系数切片, rows 块行数, cols 块列数, scratch 可选复用的临时工作缓冲
func dct2DInto(samples, out []float64, rows, cols int, scratch []float64) {
	n := rows * cols
	if n == 1 {
		out[0] = samples[0]
		return
	}
	if rows == 8 && cols == 8 {
		args := fdctColF64Args{src: &samples[0], dst: &out[0], c: &fdctSIMDConstF64}
		fdct2D8x8F64SIMD(&args)
		return
	}
	if rows == 16 && cols == 16 {
		var tmp1, tmp2 [256]float64
		a1 := fdctColF64Args{src: &samples[0], dst: &tmp1[0], c: &fdctSIMDConstF64, strideBytes: 16 * 8, cols: 16}
		fdctCol16F64SIMD(&a1)
		transposeSquareF64(tmp1[:], tmp2[:], 16)
		a2 := fdctColF64Args{src: &tmp2[0], dst: &out[0], c: &fdctSIMDConstF64, strideBytes: 16 * 8, cols: 16}
		fdctCol16F64SIMD(&a2)
		return
	}
	if rows == 32 && cols == 32 {
		var buf []float64
		if len(scratch) >= 2048 {
			buf = scratch[:2048]
		} else {
			buf = make([]float64, 2048)
		}
		tmp1 := buf[:1024]
		tmp2 := buf[1024:2048]
		a1 := fdctColF64Args{src: &samples[0], dst: &tmp1[0], c: &fdctSIMDConstF64, strideBytes: 32 * 8, cols: 32}
		fdctCol32F64SIMD(&a1)
		transposeSquareF64(tmp1, tmp2, 32)
		a2 := fdctColF64Args{src: &tmp2[0], dst: &out[0], c: &fdctSIMDConstF64, strideBytes: 32 * 8, cols: 32}
		fdctCol32F64SIMD(&a2)
		return
	}
	if rows == 64 && cols == 64 {
		var buf []float64
		if len(scratch) >= 8192 {
			buf = scratch[:8192]
		} else {
			buf = make([]float64, 8192)
		}
		tmp1 := buf[:4096]
		tmp2 := buf[4096:8192]
		fdctCol64F64(samples, tmp1, tmp2, 64, false)
		transposeSquareF64(tmp1, tmp2, 64)
		fdctCol64F64(tmp2, out, tmp1, 64, false)
		return
	}
	var stk [192]float64
	var buf []float64
	needWork := 0
	maxDim := max(rows, cols)
	minDim := min(rows, cols)
	switch maxDim {
	case 64:
		needWork = 64 * maxDim
	case 128:
		needWork = 192 * maxDim
	case 256:
		needWork = 448 * maxDim
	}
	if maxDim >= 64 && minDim > 0 {
		needWork = max(needWork, (maxDim*7/4)*minDim)
	}
	totalNeed := max(3*n, 2*n+needWork)
	if totalNeed <= len(stk) {
		buf = stk[:totalNeed]
	} else if len(scratch) >= totalNeed {
		buf = scratch[:totalNeed]
	} else {
		buf = make([]float64, totalNeed)
	}
	dct1 := buf[0:n]
	dct1T := buf[n : 2*n]
	colWork := buf[2*n:]
	columnDCT(samples, dct1, rows, cols, colWork)
	transposeMatrix(dct1, dct1T, rows, cols)
	if cols > rows {
		dct2 := buf[2*n : 3*n]
		var w2 []float64
		if len(buf) > 3*n {
			w2 = buf[3*n:]
		}
		columnDCT(dct1T, dct2, cols, rows, w2)
		transposeMatrix(dct2, out, cols, rows)
		return
	}
	columnDCT(dct1T, out, cols, rows, colWork)
}

// dct2D 按JXL约定方向对二维样本块执行可分离二维正向DCT变换
// 入参: samples 行主序输入样本块, rows 块行数, cols 块列数
// 返回: []float64 变换后的二维频率系数切片
func dct2D(samples []float64, rows, cols int) []float64 {
	out := make([]float64, rows*cols)
	dct2DInto(samples, out, rows, cols, nil)
	return out
}

// transposeSquareF64 对方阵执行4x4缓存友好分块转置
// 入参: src 行主序输入方阵, dst 行主序输出方阵, n 方阵边长（4的倍数）
func transposeSquareF64(src, dst []float64, n int) {
	_ = src[n*n-1]
	_ = dst[n*n-1]
	for r := 0; r < n; r += 4 {
		s0 := src[r*n:]
		s1 := src[(r+1)*n:]
		s2 := src[(r+2)*n:]
		s3 := src[(r+3)*n:]
		for c := 0; c < n; c += 4 {
			d0 := dst[c*n+r:]
			d1 := dst[(c+1)*n+r:]
			d2 := dst[(c+2)*n+r:]
			d3 := dst[(c+3)*n+r:]
			d0[0], d0[1], d0[2], d0[3] = s0[c], s1[c], s2[c], s3[c]
			d1[0], d1[1], d1[2], d1[3] = s0[c+1], s1[c+1], s2[c+1], s3[c+1]
			d2[0], d2[1], d2[2], d2[3] = s0[c+2], s1[c+2], s2[c+2], s3[c+2]
			d3[0], d3[1], d3[2], d3[3] = s0[c+3], s1[c+3], s2[c+3], s3[c+3]
		}
	}
}

// transposeSquareF32 对单精度方阵执行SIMD分块转置
// 入参: src 行主序输入方阵, dst 行主序输出方阵, n 方阵边长
func transposeSquareF32(src, dst []float32, n int) {
	if n <= 0 {
		return
	}
	args := transposeF32Args{src: &src[0], dst: &dst[0], rows: int64(n), cols: int64(n)}
	transposeRectF32SIMD(&args)
}

// idctCol64F64 基于SIMD 32点双精度列IDCT与一级Lee分解执行64行逐列IDCT
// 入参: src 64xcols源矩阵, dst 64xcols目标矩阵, work 长度至少为64*cols的临时缓冲, cols 列数
func idctCol64F64(src, dst, work []float64, cols int) {
	half := 32 * cols
	ev := work[:half]
	od := work[half : 2*half]
	copy(ev[:cols], src[:cols])
	copy(od[:cols], src[cols:2*cols])
	for r := 1; r < 32; r++ {
		copy(ev[r*cols:(r+1)*cols], src[2*r*cols:(2*r+1)*cols])
		sPrev := src[(2*r-1)*cols : 2*r*cols]
		sNext := src[(2*r+1)*cols : (2*r+2)*cols]
		dRow := od[r*cols : (r+1)*cols]
		_ = sPrev[cols-1]
		_ = sNext[cols-1]
		_ = dRow[cols-1]
		for c := range cols {
			dRow[c] = sPrev[c] + sNext[c]
		}
	}
	strideBytes := int64(cols) * 8
	evArgs := idctColF64Args{src: &ev[0], dst: &ev[0], c: &idctSIMDConstF64, strideBytes: strideBytes, cols: int64(cols), unscaled: 0}
	odArgs := idctColF64Args{src: &od[0], dst: &od[0], c: &idctSIMDConstF64, strideBytes: strideBytes, cols: int64(cols), unscaled: 1}
	idctCol32F64SIMD(&evArgs)
	idctCol32F64SIMD(&odArgs)
	for r := range 32 {
		s := s2Sec64Table[r]
		eRow := ev[r*cols : (r+1)*cols]
		oRow := od[r*cols : (r+1)*cols]
		dTop := dst[r*cols : (r+1)*cols]
		dBot := dst[(63-r)*cols : (64-r)*cols]
		_ = eRow[cols-1]
		_ = oRow[cols-1]
		_ = dTop[cols-1]
		_ = dBot[cols-1]
		for c := range cols {
			u := eRow[c]
			v := oRow[c] * s
			dTop[c] = u + v
			dBot[c] = u - v
		}
	}
}

// idct2DInto 将二维频率系数逆变换为空间样本并写入指定输出切片以复用临时缓冲
// 入参: coeffs 输入二维频率系数, out 输出空间样本切片, rows 目标样本行数, cols 目标样本列数, scratch 可选复用的临时工作缓冲
func idct2DInto(coeffs, out []float64, rows, cols int, scratch []float64) {
	n := rows * cols
	if n == 1 {
		out[0] = coeffs[0]
		return
	}
	if rows == 8 && cols == 8 {
		args := idctColF64Args{src: &coeffs[0], dst: &out[0], c: &idctSIMDConstF64}
		idct2D8x8F64SIMD(&args)
		return
	}
	if rows == 16 && cols == 16 {
		var tmp1, tmp2 [256]float64
		a1 := idctColF64Args{src: &coeffs[0], dst: &tmp1[0], c: &idctSIMDConstF64, strideBytes: 16 * 8, cols: 16}
		idctCol16F64SIMD(&a1)
		transposeSquareF64(tmp1[:], tmp2[:], 16)
		a2 := idctColF64Args{src: &tmp2[0], dst: &out[0], c: &idctSIMDConstF64, strideBytes: 16 * 8, cols: 16}
		idctCol16F64SIMD(&a2)
		return
	}
	if rows == 32 && cols == 32 {
		var buf []float64
		if len(scratch) >= 2048 {
			buf = scratch[:2048]
		} else {
			buf = make([]float64, 2048)
		}
		tmp1 := buf[:1024]
		tmp2 := buf[1024:2048]
		a1 := idctColF64Args{src: &coeffs[0], dst: &tmp1[0], c: &idctSIMDConstF64, strideBytes: 32 * 8, cols: 32}
		idctCol32F64SIMD(&a1)
		transposeSquareF64(tmp1, tmp2, 32)
		a2 := idctColF64Args{src: &tmp2[0], dst: &out[0], c: &idctSIMDConstF64, strideBytes: 32 * 8, cols: 32}
		idctCol32F64SIMD(&a2)
		return
	}
	if rows == 64 && cols == 64 {
		var buf []float64
		if len(scratch) >= 8192 {
			buf = scratch[:8192]
		} else {
			buf = make([]float64, 8192)
		}
		tmp1 := buf[:4096]
		tmp2 := buf[4096:8192]
		idctCol64F64(coeffs, tmp1, tmp2, 64)
		transposeSquareF64(tmp1, tmp2, 64)
		idctCol64F64(tmp2, out, tmp1, 64)
		return
	}
	var stk [128]float64
	var buf []float64
	if n <= 64 {
		buf = stk[:2*n]
	} else if len(scratch) >= 2*n {
		buf = scratch[:2*n]
	} else {
		buf = make([]float64, 2*n)
	}
	var dct2 []float64
	if cols > rows {
		dct2 = buf[0:n]
		transposeMatrix(coeffs, dct2, rows, cols)
	} else {
		dct2 = coeffs
	}
	dct1 := buf[n : 2*n]
	columnIDCTTranspose(dct2, dct1, cols, rows)
	columnIDCT(dct1, out, rows, cols)
}

// transposeRectF32 使用SIMD分块转置将rows*cols单精度矩阵转置写入cols*rows目标矩阵
// 入参: src 源单精度矩阵, dst 目标单精度矩阵, rows 源行数, cols 源列数
func transposeRectF32(src, dst []float32, rows, cols int) {
	if rows <= 0 || cols <= 0 {
		return
	}
	args := transposeF32Args{src: &src[0], dst: &dst[0], rows: int64(rows), cols: int64(cols)}
	transposeRectF32SIMD(&args)
}

// idctCol64F32 基于32点单精度SIMD列IDCT与一级Lee分解执行64行逐列IDCT
// 入参: src 64xcols源单精度矩阵, dst 64xcols目标单精度矩阵（允许与src相同）, work 长度至少为64*cols的临时缓冲, cols 列数, unscaled 为真时执行未归一化版本
func idctCol64F32(src, dst, work []float32, cols int, unscaled bool) {
	half := 32 * cols
	ev := work[:half]
	od := work[half : 2*half]
	splitArgs := idctLeeSplitF32Args{src: &src[0], ev: &ev[0], od: &od[0], half: 32, cols: int64(cols)}
	idctLeeSplitF32SIMD(&splitArgs)
	strideBytes := int64(cols) * 4
	var uFlag int64
	if unscaled {
		uFlag = 1
	}
	evArgs := idctColF32Args{src: &ev[0], dst: &ev[0], c: &idctSIMDConstF32, strideBytes: strideBytes, cols: int64(cols), unscaled: uFlag}
	odArgs := idctColF32Args{src: &od[0], dst: &od[0], c: &idctSIMDConstF32, strideBytes: strideBytes, cols: int64(cols), unscaled: 1}
	idctCol32F32SIMD(&evArgs)
	idctCol32F32SIMD(&odArgs)
	sec := &idctSIMDConstLargeF32.s2Sec64[0]
	if unscaled {
		sec = &idctSIMDConstLargeF32.sec64[0]
	}
	mergeArgs := idctLeeMergeF32Args{ev: &ev[0], od: &od[0], dst: &dst[0], sec: sec, half: 32, cols: int64(cols)}
	idctLeeMergeF32SIMD(&mergeArgs)
}

// idctCol128F32 基于64点单精度列IDCT与一级Lee分解执行128行逐列IDCT
// 入参: src 128xcols源单精度矩阵, dst 128xcols目标单精度矩阵（允许与src相同）, work 长度至少为192*cols的临时缓冲, cols 列数, unscaled 为真时执行未归一化版本
func idctCol128F32(src, dst, work []float32, cols int, unscaled bool) {
	half := 64 * cols
	ev := work[:half]
	od := work[half : 2*half]
	subWork := work[2*half : 3*half]
	splitArgs := idctLeeSplitF32Args{src: &src[0], ev: &ev[0], od: &od[0], half: 64, cols: int64(cols)}
	idctLeeSplitF32SIMD(&splitArgs)
	idctCol64F32(ev, ev, subWork, cols, unscaled)
	idctCol64F32(od, od, subWork, cols, true)
	sec := &idctSIMDConstLargeF32.s2Sec128[0]
	if unscaled {
		sec = &idctSIMDConstLargeF32.sec128[0]
	}
	mergeArgs := idctLeeMergeF32Args{ev: &ev[0], od: &od[0], dst: &dst[0], sec: sec, half: 64, cols: int64(cols)}
	idctLeeMergeF32SIMD(&mergeArgs)
}

// idctCol256F32 基于128点单精度列IDCT与一级Lee分解执行256行逐列IDCT
// 入参: src 256xcols源单精度矩阵, dst 256xcols目标单精度矩阵（允许与src相同）, work 长度至少为448*cols的临时缓冲, cols 列数, unscaled 为真时执行未归一化版本
func idctCol256F32(src, dst, work []float32, cols int, unscaled bool) {
	half := 128 * cols
	ev := work[:half]
	od := work[half : 2*half]
	subWork := work[2*half : 2*half+192*cols]
	splitArgs := idctLeeSplitF32Args{src: &src[0], ev: &ev[0], od: &od[0], half: 128, cols: int64(cols)}
	idctLeeSplitF32SIMD(&splitArgs)
	idctCol128F32(ev, ev, subWork, cols, unscaled)
	idctCol128F32(od, od, subWork, cols, true)
	sec := &idctSIMDConstLargeF32.s2Sec256[0]
	if unscaled {
		sec = &idctSIMDConstLargeF32.sec256[0]
	}
	mergeArgs := idctLeeMergeF32Args{ev: &ev[0], od: &od[0], dst: &dst[0], sec: sec, half: 128, cols: int64(cols)}
	idctLeeMergeF32SIMD(&mergeArgs)
}

// idctColDispatchF32 按1D变换长度分发至1至256点单精度SIMD列IDCT内核
// 入参: n 1D列变换点数, src 源单精度矩阵, dst 目标单精度矩阵, work 64点及以上使用的临时工作缓冲, cols 列数
func idctColDispatchF32(n int, src, dst, work []float32, cols int) {
	switch n {
	case 1:
		if &src[0] != &dst[0] {
			copy(dst[:cols], src[:cols])
		}
	case 2:
		for c := range cols {
			a, b := src[c], src[cols+c]
			dst[c] = a + b
			dst[cols+c] = a - b
		}
	case 4:
		args := idctColF32Args{src: &src[0], dst: &dst[0], c: &idctSIMDConstF32, strideBytes: int64(cols) * 4, cols: int64(cols)}
		idctCol4F32SIMD(&args)
	case 8:
		args := idctColF32Args{src: &src[0], dst: &dst[0], c: &idctSIMDConstF32, strideBytes: int64(cols) * 4, cols: int64(cols)}
		idctCol8F32SIMD(&args)
	case 16:
		args := idctColF32Args{src: &src[0], dst: &dst[0], c: &idctSIMDConstF32, strideBytes: int64(cols) * 4, cols: int64(cols)}
		idctCol16F32SIMD(&args)
	case 32:
		args := idctColF32Args{src: &src[0], dst: &dst[0], c: &idctSIMDConstF32, strideBytes: int64(cols) * 4, cols: int64(cols)}
		idctCol32F32SIMD(&args)
	case 64:
		idctCol64F32(src, dst, work, cols, false)
	case 128:
		idctCol128F32(src, dst, work, cols, false)
	case 256:
		idctCol256F32(src, dst, work, cols, false)
	}
}

// idct2DIntoF32 使用SIMD单精度内核将1x1至256x256方阵及全部混合维度矩形频率系数块逆变换为单精度空间样本
// 入参: coeffs 输入单精度二维频率系数, out 输出单精度空间样本切片, rows 目标样本行数, cols 目标样本列数, scratch 可选复用的单精度临时缓冲
func idct2DIntoF32(coeffs, out []float32, rows, cols int, scratch []float32) {
	if rows == 1 && cols == 1 {
		out[0] = coeffs[0]
		return
	}
	if rows == 8 && cols == 8 {
		args := idctColF32Args{src: &coeffs[0], dst: &out[0], c: &idctSIMDConstF32}
		idct2D8x8F32SIMD(&args)
		return
	}
	if rows == 16 && cols == 16 {
		var tmp1, tmp2 [256]float32
		a1 := idctColF32Args{src: &coeffs[0], dst: &tmp1[0], c: &idctSIMDConstF32, strideBytes: 16 * 4, cols: 16}
		idctCol16F32SIMD(&a1)
		transposeSquareF32(tmp1[:], tmp2[:], 16)
		a2 := idctColF32Args{src: &tmp2[0], dst: &out[0], c: &idctSIMDConstF32, strideBytes: 16 * 4, cols: 16}
		idctCol16F32SIMD(&a2)
		return
	}
	if rows == 32 && cols == 32 {
		var buf []float32
		if len(scratch) >= 2048 {
			buf = scratch[:2048]
		} else {
			buf = make([]float32, 2048)
		}
		tmp1 := buf[:1024]
		tmp2 := buf[1024:2048]
		a1 := idctColF32Args{src: &coeffs[0], dst: &tmp1[0], c: &idctSIMDConstF32, strideBytes: 32 * 4, cols: 32}
		idctCol32F32SIMD(&a1)
		transposeSquareF32(tmp1, tmp2, 32)
		a2 := idctColF32Args{src: &tmp2[0], dst: &out[0], c: &idctSIMDConstF32, strideBytes: 32 * 4, cols: 32}
		idctCol32F32SIMD(&a2)
		return
	}
	if rows == 64 && cols == 64 {
		var buf []float32
		if len(scratch) >= 8192 {
			buf = scratch[:8192]
		} else {
			buf = make([]float32, 8192)
		}
		tmp1 := buf[:4096]
		tmp2 := buf[4096:8192]
		idctCol64F32(coeffs, tmp1, tmp2, 64, false)
		transposeSquareF32(tmp1, tmp2, 64)
		idctCol64F32(tmp2, out, tmp1, 64, false)
		return
	}
	n := rows * cols
	if max(rows, cols) >= 128 {
		var buf []float32
		if len(scratch) >= 3*n {
			buf = scratch[:3*n]
		} else {
			buf = make([]float32, 3*n)
		}
		tmp1 := buf[:n]
		work := buf[n : 3*n]
		if rows >= cols {
			idctColDispatchF32(cols, coeffs, tmp1, work, rows)
			transposeRectF32(tmp1, out, cols, rows)
			idctColDispatchF32(rows, out, out, work, cols)
			return
		}
		transposeRectF32(coeffs, tmp1, rows, cols)
		idctColDispatchF32(cols, tmp1, tmp1, work, rows)
		transposeRectF32(tmp1, out, cols, rows)
		idctColDispatchF32(rows, out, out, work, cols)
		return
	}
	var stk [512]float32
	var tmp1, tmp2 []float32
	if n <= 256 {
		tmp1 = stk[:n]
		tmp2 = stk[n : 2*n]
	} else if len(scratch) >= 2*n {
		tmp1 = scratch[:n]
		tmp2 = scratch[n : 2*n]
	} else {
		buf := make([]float32, 2*n)
		tmp1 = buf[:n]
		tmp2 = buf[n : 2*n]
	}
	if rows >= cols {
		idctColDispatchF32(cols, coeffs, tmp1, tmp2, rows)
		transposeRectF32(tmp1, tmp2, cols, rows)
		idctColDispatchF32(rows, tmp2, out, tmp1, cols)
		return
	}
	transposeRectF32(coeffs, tmp1, rows, cols)
	idctColDispatchF32(cols, tmp1, tmp1, tmp2, rows)
	transposeRectF32(tmp1, tmp2, cols, rows)
	idctColDispatchF32(rows, tmp2, out, tmp1, cols)
}

// auxIDCT2x2F32 对单精度8x8块左上角s*s子区域原地执行一轮2x2子块逆变换
// 入参: block 原地更新的单精度8x8块切片, s 当前参与逆变换的子区域边长（2、4或8）
func auxIDCT2x2F32(block []float32, s int) {
	num := s >> 1
	var res [64]float32
	for y := range num {
		r0 := y * 8
		r1 := (y + num) * 8
		d0 := (y * 2) * s
		d1 := (y*2 + 1) * s
		for x := range num {
			c00 := block[r0+x]
			c01 := block[r0+num+x]
			c10 := block[r1+x]
			c11 := block[r1+num+x]
			res[d0+x*2] = c00 + c01 + c10 + c11
			res[d0+x*2+1] = c00 + c01 - c10 - c11
			res[d1+x*2] = c00 - c01 + c10 - c11
			res[d1+x*2+1] = c00 - c01 - c10 + c11
		}
	}
	for y := range s {
		copy(block[y*8:y*8+s], res[y*s:(y+1)*s])
	}
}

// transformSmallBlockF32 使用单精度SIMD列内核对DCT2x2、DCT4x4、DCT8x4与DCT4x8小块执行零堆分配逆变换
// 入参: coeffs 64元素单精度频率系数切片, out 64元素单精度输出空间样本切片, dctType 变长DCT类型编号
func transformSmallBlockF32(coeffs, out []float32, dctType int) {
	switch dctType {
	case dct2x2:
		copy(out[:64], coeffs[:64])
		auxIDCT2x2F32(out[:64], 2)
		auxIDCT2x2F32(out[:64], 4)
		auxIDCT2x2F32(out[:64], 8)
	case dct4x4:
		var bufA, bufB [64]float32
		c00, c01, c10, c11 := coeffs[0], coeffs[1], coeffs[8], coeffs[9]
		for y := range 2 {
			for x := range 2 {
				for iy := range 4 {
					sRow := (y + iy*2) * 8
					dRow := (y*4 + iy) * 8
					for ix := range 4 {
						bufA[dRow+x*4+ix] = coeffs[sRow+x+ix*2]
					}
				}
			}
		}
		bufA[0] = c00 + c01 + c10 + c11
		bufA[4] = c00 + c01 - c10 - c11
		bufA[32] = c00 - c01 + c10 - c11
		bufA[36] = c00 - c01 - c10 + c11
		a0 := idctColF32Args{src: &bufA[0], dst: &bufB[0], c: &idctSIMDConstF32, strideBytes: 8 * 4, cols: 8}
		idctCol4F32SIMD(&a0)
		a1 := idctColF32Args{src: &bufA[32], dst: &bufB[32], c: &idctSIMDConstF32, strideBytes: 8 * 4, cols: 8}
		idctCol4F32SIMD(&a1)
		for qy := range 2 {
			for qx := range 2 {
				rBase := qy * 4
				cBase := qx * 4
				for r := range 4 {
					for c := range 4 {
						bufA[(rBase+c)*8+cBase+r] = bufB[(rBase+r)*8+cBase+c]
					}
				}
			}
		}
		b0 := idctColF32Args{src: &bufA[0], dst: &out[0], c: &idctSIMDConstF32, strideBytes: 8 * 4, cols: 8}
		idctCol4F32SIMD(&b0)
		b1 := idctColF32Args{src: &bufA[32], dst: &out[32], c: &idctSIMDConstF32, strideBytes: 8 * 4, cols: 8}
		idctCol4F32SIMD(&b1)
	case dct8x4:
		var bufA, bufB [64]float32
		c0, c1 := coeffs[0], coeffs[8]
		for x := range 2 {
			dBase := x * 32
			for iy := range 4 {
				copy(bufA[dBase+iy*8:dBase+(iy+1)*8], coeffs[(x+iy*2)*8:(x+iy*2+1)*8])
			}
		}
		bufA[0] = c0 + c1
		bufA[32] = c0 - c1
		a0 := idctColF32Args{src: &bufA[0], dst: &bufB[0], c: &idctSIMDConstF32, strideBytes: 8 * 4, cols: 8}
		idctCol4F32SIMD(&a0)
		a1 := idctColF32Args{src: &bufA[32], dst: &bufB[32], c: &idctSIMDConstF32, strideBytes: 8 * 4, cols: 8}
		idctCol4F32SIMD(&a1)
		for r := range 4 {
			s0 := bufB[r*8 : (r+1)*8]
			s1 := bufB[32+r*8 : 32+(r+1)*8]
			for c := range 8 {
				bufA[c*8+r] = s0[c]
				bufA[c*8+4+r] = s1[c]
			}
		}
		b0 := idctColF32Args{src: &bufA[0], dst: &out[0], c: &idctSIMDConstF32, strideBytes: 8 * 4, cols: 8}
		idctCol8F32SIMD(&b0)
	case dct4x8:
		var bufA, bufB [64]float32
		c0, c1 := coeffs[0], coeffs[8]
		for y := range 2 {
			cOff := y * 4
			for iy := range 4 {
				sRow := coeffs[(y+iy*2)*8 : (y+iy*2+1)*8]
				for ix := range 8 {
					bufA[ix*8+cOff+iy] = sRow[ix]
				}
			}
		}
		bufA[0] = c0 + c1
		bufA[4] = c0 - c1
		a0 := idctColF32Args{src: &bufA[0], dst: &bufB[0], c: &idctSIMDConstF32, strideBytes: 8 * 4, cols: 8}
		idctCol8F32SIMD(&a0)
		for ix := range 8 {
			sRow := bufB[ix*8 : (ix+1)*8]
			for iy := range 4 {
				bufA[iy*8+ix] = sRow[iy]
				bufA[32+iy*8+ix] = sRow[4+iy]
			}
		}
		b0 := idctColF32Args{src: &bufA[0], dst: &out[0], c: &idctSIMDConstF32, strideBytes: 8 * 4, cols: 8}
		idctCol4F32SIMD(&b0)
		b1 := idctColF32Args{src: &bufA[32], dst: &out[32], c: &idctSIMDConstF32, strideBytes: 8 * 4, cols: 8}
		idctCol4F32SIMD(&b1)
	case dctHornuss:
		c00, c01, c10, c11 := coeffs[0], coeffs[1], coeffs[8], coeffs[9]
		dcs := [4]float32{
			c00 + c01 + c10 + c11,
			c00 + c01 - c10 - c11,
			c00 - c01 + c10 - c11,
			c00 - c01 - c10 + c11,
		}
		for y := range 2 {
			for x := range 2 {
				blockLF := dcs[y*2+x]
				var resSum float32
				for iy := range 4 {
					startX := 0
					if iy == 0 {
						startX = 1
					}
					rOff := (y + iy*2) * 8
					for ix := startX; ix < 4; ix++ {
						resSum += coeffs[rOff+x+ix*2]
					}
				}
				center := blockLF - resSum*(1.0/16.0)
				out[(4*y+1)*8+(4*x+1)] = center
				for iy := range 4 {
					for ix := range 4 {
						if ix == 1 && iy == 1 {
							continue
						}
						out[(4*y+iy)*8+(4*x+ix)] = coeffs[(y+iy*2)*8+(x+ix*2)] + center
					}
				}
				out[(4*y)*8+(4*x)] = coeffs[(y+2)*8+(x+2)] + center
			}
		}
	case dctAFV0, dctAFV1, dctAFV2, dctAFV3:
		n := dctType - dctAFV0
		flipX := n & 1
		flipY := n >> 1
		var cAFV [16]float32
		cAFV[0] = (coeffs[0] + coeffs[8] + coeffs[1]) * 4.0
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 4; ix++ {
				cAFV[iy*4+ix] = coeffs[(iy*2)*8+(ix*2)]
			}
		}
		var sAFV [16]float32
		for j := range 16 {
			cj := cAFV[j]
			if cj == 0 {
				continue
			}
			row := &afvBasisF32[j]
			for pos := range 16 {
				sAFV[pos] += cj * row[pos]
			}
		}
		for iy := range 4 {
			sy := iy
			if flipY == 1 {
				sy = 3 - iy
			}
			dRow := (flipY*4+iy)*8 + flipX*4
			sRow := sy * 4
			for ix := range 4 {
				sx := ix
				if flipX == 1 {
					sx = 3 - ix
				}
				out[dRow+ix] = sAFV[sRow+sx]
			}
		}
		var c44, t44, s44 [16]float32
		c44[0] = coeffs[0] - coeffs[1] + coeffs[8]
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 4; ix++ {
				c44[iy*4+ix] = coeffs[(iy*2)*8+(ix*2+1)]
			}
		}
		var col4, out4 [4]float32
		for c := range 4 {
			col4[0], col4[1], col4[2], col4[3] = c44[c], c44[4+c], c44[8+c], c44[12+c]
			idct1D4F32(col4[:], t44[c*4:c*4+4])
		}
		for c := range 4 {
			col4[0], col4[1], col4[2], col4[3] = t44[c], t44[4+c], t44[8+c], t44[12+c]
			idct1D4F32(col4[:], out4[:])
			s44[c], s44[4+c], s44[8+c], s44[12+c] = out4[0], out4[1], out4[2], out4[3]
		}
		offX := 4
		if flipX == 1 {
			offX = 0
		}
		for iy := range 4 {
			copy(out[(flipY*4+iy)*8+offX:(flipY*4+iy)*8+offX+4], s44[iy*4:iy*4+4])
		}
		var c48, t48 [32]float32
		c48[0] = coeffs[0] - coeffs[8]
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 8; ix++ {
				c48[iy*8+ix] = coeffs[(1+iy*2)*8+ix]
			}
		}
		a48 := idctColF32Args{src: &c48[0], dst: &t48[0], c: &idctSIMDConstF32, strideBytes: 8 * 4, cols: 8}
		idctCol4F32SIMD(&a48)
		offY := 4
		if flipY == 1 {
			offY = 0
		}
		for iy := range 4 {
			idct1D8F32(t48[iy*8:iy*8+8], out[(offY+iy)*8:(offY+iy)*8+8])
		}
	}
}

// idct2D 分配输出切片并执行可分离二维逆向IDCT变换
// 入参: coeffs 输入二维频率系数, rows 目标样本行数, cols 目标样本列数
// 返回: []float64 重建后的空间样本切片
func idct2D(coeffs []float64, rows, cols int) []float64 {
	out := make([]float64, rows*cols)
	idct2DInto(coeffs, out, rows, cols, nil)
	return out
}

// scaleF 查表返回大尺寸VarDCT块低频子块LLF对应的JXL余弦乘积缩放因子
// 入参: c 低频频率坐标, b 对应维度的完整变换尺寸
// 返回: float64 对应的低频系数缩放倍率
func scaleF(c, b int) float64 {
	if c == 0 {
		return 1.0
	}
	if b >= 8 && b <= 256 && (b&(b-1)) == 0 && c > 0 && c < 32 {
		return llfScaleTableF64[bits.TrailingZeros(uint(b))-3][c]
	}
	bf := float64(b)
	cf := float64(c)
	inv := math.Cos(cf*math.Pi/(2.0*bf)) * math.Cos(cf*math.Pi/bf) * math.Cos(2.0*cf*math.Pi/bf)
	return 1.0 / inv
}

// computeLLF 将8x8网格低频平面值正向变换并查表缩放填入大尺寸DCT块的低频系数区
// 入参: lfBlock 覆盖网格的低频平面值切片, dctType 变长DCT类型编号, dstCoeffs 待写入低频项的目标系数数组
func computeLLF(lfBlock []float64, dctType int, dstCoeffs []float64) {
	info := dctTypes[dctType]
	if !info.isLargeDCT || (info.coveredX == 1 && info.coveredY == 1) {
		dstCoeffs[0] = lfBlock[0]
		return
	}
	rows, cols := info.coveredY, info.coveredX
	cx := info.coeffCols / 8
	cy := info.coeffRows / 8
	n := rows * cols
	var dc []float64
	var dcSmall [64]float64
	if n <= 64 {
		dc = dcSmall[:n]
		dct2DInto(lfBlock, dc, rows, cols, nil)
	} else {
		var dcLarge [1024]float64
		var scLarge [3072]float64
		dc = dcLarge[:n]
		dct2DInto(lfBlock, dc, rows, cols, scLarge[:3*n])
	}
	sfRow := &llfScaleTableF64[bits.TrailingZeros(uint(info.coeffRows))-3]
	sfCol := &llfScaleTableF64[bits.TrailingZeros(uint(info.coeffCols))-3]
	for y := range cy {
		sfY := sfRow[y]
		dOff := y * info.coeffCols
		sOff := y * cx
		for x := range cx {
			dstCoeffs[dOff+x] = dc[sOff+x] * sfY * sfCol[x]
		}
	}
}

// computeLLFF32 将8x8网格低频平面值正向变换并查表缩放填入单精度大尺寸DCT块的低频系数区
// 入参: lfBlock 覆盖网格的双精度低频平面值切片, dctType 变长DCT类型编号, dstCoeffs 待写入低频项的单精度目标系数数组
func computeLLFF32(lfBlock []float64, dctType int, dstCoeffs []float32) {
	info := dctTypes[dctType]
	if !info.isLargeDCT || (info.coveredX == 1 && info.coveredY == 1) {
		dstCoeffs[0] = float32(lfBlock[0])
		return
	}
	rows, cols := info.coveredY, info.coveredX
	cx := info.coeffCols / 8
	cy := info.coeffRows / 8
	n := rows * cols
	var dc []float64
	var dcSmall [64]float64
	if n <= 64 {
		dc = dcSmall[:n]
		dct2DInto(lfBlock, dc, rows, cols, nil)
	} else {
		var dcLarge [1024]float64
		var scLarge [3072]float64
		dc = dcLarge[:n]
		dct2DInto(lfBlock, dc, rows, cols, scLarge[:3*n])
	}
	sfRow := &llfScaleTableF64[bits.TrailingZeros(uint(info.coeffRows))-3]
	sfCol := &llfScaleTableF64[bits.TrailingZeros(uint(info.coeffCols))-3]
	for y := range cy {
		sfY := sfRow[y]
		dOff := y * info.coeffCols
		sOff := y * cx
		for x := range cx {
			dstCoeffs[dOff+x] = float32(dc[sOff+x] * sfY * sfCol[x])
		}
	}
}

// auxDCT2x2 对块左上角指定尺寸区域原地执行一轮2x2子块DCT正变换
// 入参: block 原地更新的二维块切片, stride 块行跨度, s 当前参与变换的子区域边长
func auxDCT2x2(block []float64, stride, s int) {
	num := s / 2
	var res [64]float64
	for y := range s {
		for x := range s {
			res[y*s+x] = block[y*stride+x]
		}
	}
	for y := range num {
		for x := range num {
			a := block[(y*2)*stride+x*2]
			b := block[(y*2)*stride+x*2+1]
			c := block[(y*2+1)*stride+x*2]
			d := block[(y*2+1)*stride+x*2+1]
			res[y*s+x] = 0.25 * (a + b + c + d)
			res[y*s+x+num] = 0.25 * (a + b - c - d)
			res[(y+num)*s+x] = 0.25 * (a - b + c - d)
			res[(y+num)*s+x+num] = 0.25 * (a - b - c + d)
		}
	}
	for y := range s {
		for x := range s {
			block[y*stride+x] = res[y*s+x]
		}
	}
}

// samplesToTransformCoeffsInto 按指定VarDCT变换类型将空间样本块正向变换并写入目标系数切片
// 入参: samp 输入空间样本切片, coeffs 输出系数切片, scratch 可选复用的临时工作缓冲, dctType 变长DCT类型编号
func samplesToTransformCoeffsInto(samp, coeffs, scratch []float64, dctType int) {
	info := dctTypes[dctType]
	if info.isLargeDCT {
		dct2DInto(samp, coeffs, info.rows, info.cols, scratch)
		return
	}
	clear(coeffs[:64])
	switch dctType {
	case dct2x2:
		copy(coeffs[:64], samp[:64])
		auxDCT2x2(coeffs, 8, 8)
		auxDCT2x2(coeffs, 8, 4)
		auxDCT2x2(coeffs, 8, 2)
	case dct4x4:
		var dcs [64]float64
		var sp, sub [16]float64
		for y := range 2 {
			for x := range 2 {
				for iy := range 4 {
					for ix := range 4 {
						sp[iy*4+ix] = samp[(4*y+iy)*8+(4*x+ix)]
					}
				}
				dct2DInto(sp[:], sub[:], 4, 4, nil)
				dcs[y*8+x] = sub[0]
				for iy := range 4 {
					startX := 0
					if iy == 0 {
						startX = 1
					}
					for ix := startX; ix < 4; ix++ {
						coeffs[(y+iy*2)*8+(x+ix*2)] = sub[iy*4+ix]
					}
				}
			}
		}
		auxDCT2x2(dcs[:], 8, 2)
		coeffs[0] = dcs[0]
		coeffs[1] = dcs[1]
		coeffs[8] = dcs[8]
		coeffs[9] = dcs[9]
	case dctHornuss:
		var dcs [64]float64
		for y := range 2 {
			for x := range 2 {
				center := samp[(4*y+1)*8+(4*x+1)]
				sum16 := 0.0
				for iy := range 4 {
					for ix := range 4 {
						sum16 += samp[(4*y+iy)*8+(4*x+ix)]
					}
				}
				dcs[y*8+x] = sum16 / 16.0
				for iy := range 4 {
					for ix := range 4 {
						if ix == 0 && iy == 0 {
							continue
						}
						if ix == 1 && iy == 1 {
							coeffs[(y+2)*8+(x+2)] = samp[(4*y)*8+(4*x)] - center
							continue
						}
						coeffs[(y+iy*2)*8+(x+ix*2)] = samp[(4*y+iy)*8+(4*x+ix)] - center
					}
				}
			}
		}
		auxDCT2x2(dcs[:], 8, 2)
		coeffs[0] = dcs[0]
		coeffs[1] = dcs[1]
		coeffs[8] = dcs[8]
		coeffs[9] = dcs[9]
	case dct8x4:
		var dcs [2]float64
		var sp, sub [32]float64
		for x := range 2 {
			for iy := range 8 {
				for ix := range 4 {
					sp[iy*4+ix] = samp[iy*8+x*4+ix]
				}
			}
			dct2DInto(sp[:], sub[:], 8, 4, nil)
			dcs[x] = sub[0]
			for iy := range 4 {
				startX := 0
				if iy == 0 {
					startX = 1
				}
				for ix := startX; ix < 8; ix++ {
					coeffs[(x+iy*2)*8+ix] = sub[iy*8+ix]
				}
			}
		}
		coeffs[0] = 0.5 * (dcs[0] + dcs[1])
		coeffs[8] = 0.5 * (dcs[0] - dcs[1])
	case dct4x8:
		var dcs [2]float64
		var sp, sub [32]float64
		for y := range 2 {
			for iy := range 4 {
				for ix := range 8 {
					sp[iy*8+ix] = samp[(y*4+iy)*8+ix]
				}
			}
			dct2DInto(sp[:], sub[:], 4, 8, nil)
			dcs[y] = sub[0]
			for iy := range 4 {
				startX := 0
				if iy == 0 {
					startX = 1
				}
				for ix := startX; ix < 8; ix++ {
					coeffs[(y+iy*2)*8+ix] = sub[iy*8+ix]
				}
			}
		}
		coeffs[0] = 0.5 * (dcs[0] + dcs[1])
		coeffs[8] = 0.5 * (dcs[0] - dcs[1])
	case dctAFV0, dctAFV1, dctAFV2, dctAFV3:
		n := dctType - dctAFV0
		flipX := n & 1
		flipY := n >> 1
		var sAFV [16]float64
		for iy := range 4 {
			sy := iy
			if flipY == 1 {
				sy = 3 - iy
			}
			for ix := range 4 {
				sx := ix
				if flipX == 1 {
					sx = 3 - ix
				}
				sAFV[sy*4+sx] = samp[(flipY*4+iy)*8+(flipX*4+ix)]
			}
		}
		var cAFV [16]float64
		for j := range 16 {
			sum := 0.0
			for pos := range 16 {
				sum += sAFV[pos] * afvBasis[j][pos]
			}
			cAFV[j] = sum
		}
		dcAFV := cAFV[0] * 0.25
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 4; ix++ {
				coeffs[(iy*2)*8+(ix*2)] = cAFV[iy*4+ix]
			}
		}
		offX := 4
		if flipX == 1 {
			offX = 0
		}
		var s44, c44 [16]float64
		for iy := range 4 {
			for ix := range 4 {
				s44[iy*4+ix] = samp[(flipY*4+iy)*8+(offX+ix)]
			}
		}
		dct2DInto(s44[:], c44[:], 4, 4, nil)
		dc44 := c44[0]
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 4; ix++ {
				coeffs[(iy*2)*8+(ix*2+1)] = c44[iy*4+ix]
			}
		}
		offY := 4
		if flipY == 1 {
			offY = 0
		}
		var s48, c48 [32]float64
		for iy := range 4 {
			for ix := range 8 {
				s48[iy*8+ix] = samp[(offY+iy)*8+ix]
			}
		}
		dct2DInto(s48[:], c48[:], 4, 8, nil)
		dc48 := c48[0]
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 8; ix++ {
				coeffs[(1+iy*2)*8+ix] = c48[iy*8+ix]
			}
		}
		coeffs[1] = 0.5 * (dcAFV - dc44)
		c0PlusC8 := 0.5 * (dcAFV + dc44)
		coeffs[0] = 0.5 * (c0PlusC8 + dc48)
		coeffs[8] = 0.5 * (c0PlusC8 - dc48)
	default:
		dct2DInto(samp, coeffs, 8, 8, scratch)
	}
}

// samplesToTransformCoeffs 按指定VarDCT变换类型将空间样本块正向变换为系数数组
// 入参: samp 输入空间样本切片, dctType 变长DCT类型编号
// 返回: []float64 正向变换得到的系数切片
func samplesToTransformCoeffs(samp []float64, dctType int) []float64 {
	info := dctTypes[dctType]
	n := 64
	if info.isLargeDCT {
		n = info.rows * info.cols
	}
	coeffs := make([]float64, n)
	samplesToTransformCoeffsInto(samp, coeffs, nil, dctType)
	return coeffs
}

// fdctCol64F32 基于单精度32点SIMD列正向DCT与一级Lee分解执行64行逐列正向DCT
// 入参: src 64xcols源单精度矩阵, dst 64xcols目标单精度矩阵, work 长度至少为64*cols的临时缓冲, cols 列数, unscaled 为真时执行未归一化版本
func fdctCol64F32(src, dst, work []float32, cols int, unscaled bool) {
	half := 32 * cols
	ev := work[:half]
	od := work[half : 2*half]
	sec := &fdctSIMDConstLargeF32.s2Sec64Div64
	var uFlag int64
	if unscaled {
		sec = &fdctSIMDConstLargeF32.sec64
		uFlag = 1
	}
	for r := range 32 {
		aRow := src[r*cols : (r+1)*cols]
		bRow := src[(63-r)*cols : (64-r)*cols]
		eRow := ev[r*cols : (r+1)*cols]
		oRow := od[r*cols : (r+1)*cols]
		s := sec[r]
		_ = aRow[cols-1]
		_ = bRow[cols-1]
		_ = eRow[cols-1]
		_ = oRow[cols-1]
		if unscaled {
			for c := range cols {
				a, b := aRow[c], bRow[c]
				eRow[c] = a + b
				oRow[c] = (a - b) * s
			}
		} else {
			for c := range cols {
				a, b := aRow[c], bRow[c]
				eRow[c] = (a + b) * 0.5
				oRow[c] = (a - b) * s
			}
		}
	}
	strideBytes := int64(cols) * 4
	evArgs := fdctColF32Args{src: &ev[0], dst: &ev[0], c: &fdctSIMDConstF32, strideBytes: strideBytes, cols: int64(cols), unscaled: uFlag}
	odArgs := fdctColF32Args{src: &od[0], dst: &od[0], c: &fdctSIMDConstF32, strideBytes: strideBytes, cols: int64(cols), unscaled: 1}
	fdctCol32F32SIMD(&evArgs)
	fdctCol32F32SIMD(&odArgs)
	for r := range 31 {
		eRow := ev[r*cols : (r+1)*cols]
		o0 := od[r*cols : (r+1)*cols]
		o1 := od[(r+1)*cols : (r+2)*cols]
		dEven := dst[(2*r)*cols : (2*r+1)*cols]
		dOdd := dst[(2*r+1)*cols : (2*r+2)*cols]
		copy(dEven, eRow)
		_ = o0[cols-1]
		_ = o1[cols-1]
		_ = dOdd[cols-1]
		for c := range cols {
			dOdd[c] = o0[c] + o1[c]
		}
	}
	copy(dst[62*cols:63*cols], ev[31*cols:32*cols])
	copy(dst[63*cols:64*cols], od[31*cols:32*cols])
}

// fdctCol128F32 基于单精度64点列正向DCT与一级Lee分解执行128行逐列正向DCT
// 入参: src 128xcols源单精度矩阵, dst 128xcols目标单精度矩阵, work 长度至少为192*cols的临时缓冲, cols 列数, unscaled 为真时执行未归一化版本
func fdctCol128F32(src, dst, work []float32, cols int, unscaled bool) {
	half := 64 * cols
	ev := work[:half]
	od := work[half : 2*half]
	subWork := work[2*half : 3*half]
	sec := &fdctSIMDConstLargeF32.s2Sec128Div128
	if unscaled {
		sec = &fdctSIMDConstLargeF32.sec128
	}
	for r := range 64 {
		aRow := src[r*cols : (r+1)*cols]
		bRow := src[(127-r)*cols : (128-r)*cols]
		eRow := ev[r*cols : (r+1)*cols]
		oRow := od[r*cols : (r+1)*cols]
		s := sec[r]
		_ = aRow[cols-1]
		_ = bRow[cols-1]
		_ = eRow[cols-1]
		_ = oRow[cols-1]
		if unscaled {
			for c := range cols {
				a, b := aRow[c], bRow[c]
				eRow[c] = a + b
				oRow[c] = (a - b) * s
			}
		} else {
			for c := range cols {
				a, b := aRow[c], bRow[c]
				eRow[c] = (a + b) * 0.5
				oRow[c] = (a - b) * s
			}
		}
	}
	fdctCol64F32(ev, ev, subWork, cols, unscaled)
	fdctCol64F32(od, od, subWork, cols, true)
	for r := range 63 {
		eRow := ev[r*cols : (r+1)*cols]
		o0 := od[r*cols : (r+1)*cols]
		o1 := od[(r+1)*cols : (r+2)*cols]
		dEven := dst[(2*r)*cols : (2*r+1)*cols]
		dOdd := dst[(2*r+1)*cols : (2*r+2)*cols]
		copy(dEven, eRow)
		_ = o0[cols-1]
		_ = o1[cols-1]
		_ = dOdd[cols-1]
		for c := range cols {
			dOdd[c] = o0[c] + o1[c]
		}
	}
	copy(dst[126*cols:127*cols], ev[63*cols:64*cols])
	copy(dst[127*cols:128*cols], od[63*cols:64*cols])
}

// fdctCol256F32 基于单精度128点列正向DCT与一级Lee分解执行256行逐列正向DCT
// 入参: src 256xcols源单精度矩阵, dst 256xcols目标单精度矩阵, work 长度至少为448*cols的临时缓冲, cols 列数
func fdctCol256F32(src, dst, work []float32, cols int) {
	half := 128 * cols
	ev := work[:half]
	od := work[half : 2*half]
	subWork := work[2*half : 2*half+192*cols]
	sec := &fdctSIMDConstLargeF32.s2Sec256Div256
	for r := range 128 {
		aRow := src[r*cols : (r+1)*cols]
		bRow := src[(255-r)*cols : (256-r)*cols]
		eRow := ev[r*cols : (r+1)*cols]
		oRow := od[r*cols : (r+1)*cols]
		s := sec[r]
		_ = aRow[cols-1]
		_ = bRow[cols-1]
		_ = eRow[cols-1]
		_ = oRow[cols-1]
		for c := range cols {
			a, b := aRow[c], bRow[c]
			eRow[c] = (a + b) * 0.5
			oRow[c] = (a - b) * s
		}
	}
	fdctCol128F32(ev, ev, subWork, cols, false)
	fdctCol128F32(od, od, subWork, cols, true)
	for r := range 127 {
		eRow := ev[r*cols : (r+1)*cols]
		o0 := od[r*cols : (r+1)*cols]
		o1 := od[(r+1)*cols : (r+2)*cols]
		dEven := dst[(2*r)*cols : (2*r+1)*cols]
		dOdd := dst[(2*r+1)*cols : (2*r+2)*cols]
		copy(dEven, eRow)
		_ = o0[cols-1]
		_ = o1[cols-1]
		_ = dOdd[cols-1]
		for c := range cols {
			dOdd[c] = o0[c] + o1[c]
		}
	}
	copy(dst[254*cols:255*cols], ev[127*cols:128*cols])
	copy(dst[255*cols:256*cols], od[127*cols:128*cols])
}

// fdctColDispatchF32 按1D变换长度分发至1至256点单精度SIMD列正向DCT内核
// 入参: n 1D列变换点数, src 源单精度矩阵, dst 目标单精度矩阵, work 64点及以上使用的临时工作缓冲, cols 列数
func fdctColDispatchF32(n int, src, dst, work []float32, cols int) {
	switch n {
	case 1:
		if &src[0] != &dst[0] {
			copy(dst[:cols], src[:cols])
		}
	case 2:
		for c := range cols {
			a, b := src[c], src[cols+c]
			dst[c] = (a + b) * 0.5
			dst[cols+c] = (a - b) * 0.5
		}
	case 4:
		args := fdctColF32Args{src: &src[0], dst: &dst[0], c: &fdctSIMDConstF32, strideBytes: int64(cols) * 4, cols: int64(cols)}
		fdctCol4F32SIMD(&args)
	case 8:
		args := fdctColF32Args{src: &src[0], dst: &dst[0], c: &fdctSIMDConstF32, strideBytes: int64(cols) * 4, cols: int64(cols)}
		fdctCol8F32SIMD(&args)
	case 16:
		args := fdctColF32Args{src: &src[0], dst: &dst[0], c: &fdctSIMDConstF32, strideBytes: int64(cols) * 4, cols: int64(cols)}
		fdctCol16F32SIMD(&args)
	case 32:
		args := fdctColF32Args{src: &src[0], dst: &dst[0], c: &fdctSIMDConstF32, strideBytes: int64(cols) * 4, cols: int64(cols)}
		fdctCol32F32SIMD(&args)
	case 64:
		if len(work) < 64*cols {
			work = make([]float32, 64*cols)
		}
		fdctCol64F32(src, dst, work, cols, false)
	case 128:
		if len(work) < 192*cols {
			work = make([]float32, 192*cols)
		}
		fdctCol128F32(src, dst, work, cols, false)
	case 256:
		if len(work) < 448*cols {
			work = make([]float32, 448*cols)
		}
		fdctCol256F32(src, dst, work, cols)
	}
}

// dct2DIntoF32 使用SIMD单精度内核按JXL约定方向对二维样本块执行正向DCT并写入目标切片
// 入参: samples 行主序单精度输入样本块, out 单精度输出系数切片, rows 块行数, cols 块列数, scratch 可选复用的单精度临时工作缓冲
func dct2DIntoF32(samples, out []float32, rows, cols int, scratch []float32) {
	n := rows * cols
	if n == 1 {
		out[0] = samples[0]
		return
	}
	if rows == 8 && cols == 8 {
		args := fdctColF32Args{src: &samples[0], dst: &out[0], c: &fdctSIMDConstF32, strideBytes: 8 * 4}
		fdct2D8x8F32StridedSIMD(&args)
		return
	}
	if rows == 16 && cols == 16 {
		var tmp1, tmp2 [256]float32
		a1 := fdctColF32Args{src: &samples[0], dst: &tmp1[0], c: &fdctSIMDConstF32, strideBytes: 16 * 4, cols: 16}
		fdctCol16F32SIMD(&a1)
		transposeSquareF32(tmp1[:], tmp2[:], 16)
		a2 := fdctColF32Args{src: &tmp2[0], dst: &out[0], c: &fdctSIMDConstF32, strideBytes: 16 * 4, cols: 16}
		fdctCol16F32SIMD(&a2)
		return
	}
	if rows == 32 && cols == 32 {
		var buf []float32
		if len(scratch) >= 2048 {
			buf = scratch[:2048]
		} else {
			buf = make([]float32, 2048)
		}
		tmp1 := buf[:1024]
		tmp2 := buf[1024:2048]
		a1 := fdctColF32Args{src: &samples[0], dst: &tmp1[0], c: &fdctSIMDConstF32, strideBytes: 32 * 4, cols: 32}
		fdctCol32F32SIMD(&a1)
		transposeSquareF32(tmp1, tmp2, 32)
		a2 := fdctColF32Args{src: &tmp2[0], dst: &out[0], c: &fdctSIMDConstF32, strideBytes: 32 * 4, cols: 32}
		fdctCol32F32SIMD(&a2)
		return
	}
	if rows == 64 && cols == 64 {
		var buf []float32
		if len(scratch) >= 8192 {
			buf = scratch[:8192]
		} else {
			buf = make([]float32, 8192)
		}
		tmp1 := buf[:4096]
		tmp2 := buf[4096:8192]
		fdctCol64F32(samples, tmp1, tmp2, 64, false)
		transposeSquareF32(tmp1, tmp2, 64)
		fdctCol64F32(tmp2, out, tmp1, 64, false)
		return
	}
	needWork := 0
	switch rows {
	case 64:
		needWork = max(needWork, 64*cols)
	case 128:
		needWork = max(needWork, 192*cols)
	case 256:
		needWork = max(needWork, 448*cols)
	}
	switch cols {
	case 64:
		needWork = max(needWork, 64*rows)
	case 128:
		needWork = max(needWork, 192*rows)
	case 256:
		needWork = max(needWork, 448*rows)
	}
	totalNeed := 2*n + needWork
	if cols > rows {
		totalNeed = 3*n + needWork
	}
	var stk [512]float32
	var buf []float32
	if totalNeed <= len(stk) {
		buf = stk[:totalNeed]
	} else if len(scratch) >= totalNeed {
		buf = scratch[:totalNeed]
	} else {
		buf = make([]float32, totalNeed)
	}
	dct1 := buf[0:n]
	dct1T := buf[n : 2*n]
	if cols > rows {
		dct2 := buf[2*n : 3*n]
		colWork := buf[3*n:]
		fdctColDispatchF32(rows, samples, dct1, colWork, cols)
		transposeRectF32(dct1, dct1T, rows, cols)
		fdctColDispatchF32(cols, dct1T, dct2, colWork, rows)
		transposeRectF32(dct2, out, cols, rows)
		return
	}
	colWork := buf[2*n:]
	fdctColDispatchF32(rows, samples, dct1, colWork, cols)
	transposeRectF32(dct1, dct1T, rows, cols)
	fdctColDispatchF32(cols, dct1T, out, colWork, rows)
}

// auxDCT2x2F32 对单精度8x8块左上角s*s子区域原地执行一轮2x2子块DCT正变换
// 入参: block 原地更新的单精度8x8块切片, s 当前参与变换的子区域边长（2、4或8）
func auxDCT2x2F32(block []float32, s int) {
	num := s >> 1
	var res [64]float32
	for y := range num {
		r0 := (y * 2) * 8
		r1 := (y*2 + 1) * 8
		d0 := y * s
		d1 := (y + num) * s
		for x := range num {
			a := block[r0+x*2]
			b := block[r0+x*2+1]
			c := block[r1+x*2]
			d := block[r1+x*2+1]
			res[d0+x] = 0.25 * (a + b + c + d)
			res[d0+x+num] = 0.25 * (a + b - c - d)
			res[d1+x] = 0.25 * (a - b + c - d)
			res[d1+x+num] = 0.25 * (a - b - c + d)
		}
	}
	for y := range s {
		copy(block[y*8:y*8+s], res[y*s:(y+1)*s])
	}
}

// samplesToTransformCoeffsStridedF32 从带行步长的单精度图像平面直接读取并执行指定VarDCT类型的单精度正向变换
// 入参: src 源单精度图像平面, srcStride 源平面行跨度, x0 块左上角像素X坐标, y0 块左上角像素Y坐标, coeffs 单精度输出系数切片, sampScratch 可选复用的大块样本临时切片, dctScratch 可选复用的变换工作缓冲, dctType 变长DCT类型编号
func samplesToTransformCoeffsStridedF32(src []float32, srcStride, x0, y0 int, coeffs, sampScratch, dctScratch []float32, dctType int) {
	if dctType == dct8x8 {
		args := fdctColF32Args{
			src:         &src[y0*srcStride+x0],
			dst:         &coeffs[0],
			c:           &fdctSIMDConstF32,
			strideBytes: int64(srcStride) * 4,
		}
		fdct2D8x8F32StridedSIMD(&args)
		return
	}
	info := dctTypes[dctType]
	if info.isLargeDCT {
		rows, cols := info.rows, info.cols
		size := rows * cols
		samp := sampScratch
		if len(samp) < size {
			samp = make([]float32, size)
		} else {
			samp = samp[:size]
		}
		for dy := range rows {
			sOff := (y0+dy)*srcStride + x0
			copy(samp[dy*cols:(dy+1)*cols], src[sOff:sOff+cols])
		}
		dct2DIntoF32(samp, coeffs, rows, cols, dctScratch)
		return
	}
	var samp [64]float32
	for dy := range 8 {
		sOff := (y0+dy)*srcStride + x0
		copy(samp[dy*8:(dy+1)*8], src[sOff:sOff+8])
	}
	clear(coeffs[:64])
	switch dctType {
	case dct2x2:
		copy(coeffs[:64], samp[:])
		auxDCT2x2F32(coeffs, 8)
		auxDCT2x2F32(coeffs, 4)
		auxDCT2x2F32(coeffs, 2)
	case dct4x4:
		var dcs [64]float32
		var sp, sub [16]float32
		for y := range 2 {
			for x := range 2 {
				for iy := range 4 {
					copy(sp[iy*4:(iy+1)*4], samp[(4*y+iy)*8+4*x:(4*y+iy)*8+4*x+4])
				}
				dct2DIntoF32(sp[:], sub[:], 4, 4, nil)
				dcs[y*8+x] = sub[0]
				for iy := range 4 {
					startX := 0
					if iy == 0 {
						startX = 1
					}
					for ix := startX; ix < 4; ix++ {
						coeffs[(y+iy*2)*8+(x+ix*2)] = sub[iy*4+ix]
					}
				}
			}
		}
		auxDCT2x2F32(dcs[:], 2)
		coeffs[0] = dcs[0]
		coeffs[1] = dcs[1]
		coeffs[8] = dcs[8]
		coeffs[9] = dcs[9]
	case dctHornuss:
		var dcs [64]float32
		for y := range 2 {
			for x := range 2 {
				center := samp[(4*y+1)*8+(4*x+1)]
				var sum16 float32
				for iy := range 4 {
					for ix := range 4 {
						sum16 += samp[(4*y+iy)*8+(4*x+ix)]
					}
				}
				dcs[y*8+x] = sum16 * (1.0 / 16.0)
				for iy := range 4 {
					for ix := range 4 {
						if ix == 0 && iy == 0 {
							continue
						}
						if ix == 1 && iy == 1 {
							coeffs[(y+2)*8+(x+2)] = samp[(4*y)*8+(4*x)] - center
							continue
						}
						coeffs[(y+iy*2)*8+(x+ix*2)] = samp[(4*y+iy)*8+(4*x+ix)] - center
					}
				}
			}
		}
		auxDCT2x2F32(dcs[:], 2)
		coeffs[0] = dcs[0]
		coeffs[1] = dcs[1]
		coeffs[8] = dcs[8]
		coeffs[9] = dcs[9]
	case dct8x4:
		var dcs [2]float32
		var sp, sub [32]float32
		for x := range 2 {
			for iy := range 8 {
				copy(sp[iy*4:(iy+1)*4], samp[iy*8+x*4:iy*8+x*4+4])
			}
			dct2DIntoF32(sp[:], sub[:], 8, 4, nil)
			dcs[x] = sub[0]
			for iy := range 4 {
				startX := 0
				if iy == 0 {
					startX = 1
				}
				for ix := startX; ix < 8; ix++ {
					coeffs[(x+iy*2)*8+ix] = sub[iy*8+ix]
				}
			}
		}
		coeffs[0] = 0.5 * (dcs[0] + dcs[1])
		coeffs[8] = 0.5 * (dcs[0] - dcs[1])
	case dct4x8:
		var dcs [2]float32
		var sp, sub [32]float32
		for y := range 2 {
			for iy := range 4 {
				copy(sp[iy*8:(iy+1)*8], samp[(y*4+iy)*8:(y*4+iy)*8+8])
			}
			dct2DIntoF32(sp[:], sub[:], 4, 8, nil)
			dcs[y] = sub[0]
			for iy := range 4 {
				startX := 0
				if iy == 0 {
					startX = 1
				}
				for ix := startX; ix < 8; ix++ {
					coeffs[(y+iy*2)*8+ix] = sub[iy*8+ix]
				}
			}
		}
		coeffs[0] = 0.5 * (dcs[0] + dcs[1])
		coeffs[8] = 0.5 * (dcs[0] - dcs[1])
	case dctAFV0, dctAFV1, dctAFV2, dctAFV3:
		n := dctType - dctAFV0
		flipX := n & 1
		flipY := n >> 1
		var sAFV [16]float32
		for iy := range 4 {
			sy := iy
			if flipY == 1 {
				sy = 3 - iy
			}
			for ix := range 4 {
				sx := ix
				if flipX == 1 {
					sx = 3 - ix
				}
				sAFV[sy*4+sx] = samp[(flipY*4+iy)*8+(flipX*4+ix)]
			}
		}
		var cAFV [16]float32
		for j := range 16 {
			var sum float32
			row := &afvBasisF32[j]
			for pos := range 16 {
				sum += sAFV[pos] * row[pos]
			}
			cAFV[j] = sum
		}
		dcAFV := cAFV[0] * 0.25
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 4; ix++ {
				coeffs[(iy*2)*8+(ix*2)] = cAFV[iy*4+ix]
			}
		}
		offX := 4
		if flipX == 1 {
			offX = 0
		}
		var s44, c44 [16]float32
		for iy := range 4 {
			copy(s44[iy*4:(iy+1)*4], samp[(flipY*4+iy)*8+offX:(flipY*4+iy)*8+offX+4])
		}
		dct2DIntoF32(s44[:], c44[:], 4, 4, nil)
		dc44 := c44[0]
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 4; ix++ {
				coeffs[(iy*2)*8+(ix*2+1)] = c44[iy*4+ix]
			}
		}
		offY := 4
		if flipY == 1 {
			offY = 0
		}
		var s48, c48 [32]float32
		for iy := range 4 {
			copy(s48[iy*8:(iy+1)*8], samp[(offY+iy)*8:(offY+iy)*8+8])
		}
		dct2DIntoF32(s48[:], c48[:], 4, 8, nil)
		dc48 := c48[0]
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 8; ix++ {
				coeffs[(1+iy*2)*8+ix] = c48[iy*8+ix]
			}
		}
		coeffs[1] = 0.5 * (dcAFV - dc44)
		c0PlusC8 := 0.5 * (dcAFV + dc44)
		coeffs[0] = 0.5 * (c0PlusC8 + dc48)
		coeffs[8] = 0.5 * (c0PlusC8 - dc48)
	default:
		dct2DIntoF32(samp[:], coeffs, 8, 8, dctScratch)
	}
}

// auxIDCT2x2 对块左上角指定尺寸区域原地执行一轮2x2子块DCT逆变换
// 入参: block 原地更新的二维块切片, stride 块行跨度, s 当前参与逆变换的子区域边长
func auxIDCT2x2(block []float64, stride, s int) {
	num := s / 2
	var res [64]float64
	for y := range s {
		for x := range s {
			res[y*s+x] = block[y*stride+x]
		}
	}
	for y := range num {
		for x := range num {
			c00 := block[y*stride+x]
			c01 := block[y*stride+num+x]
			c10 := block[(y+num)*stride+x]
			c11 := block[(y+num)*stride+num+x]
			res[(y*2)*s+x*2] = c00 + c01 + c10 + c11
			res[(y*2)*s+x*2+1] = c00 + c01 - c10 - c11
			res[(y*2+1)*s+x*2] = c00 - c01 + c10 - c11
			res[(y*2+1)*s+x*2+1] = c00 - c01 - c10 + c11
		}
	}
	for y := range s {
		for x := range s {
			block[y*stride+x] = res[y*s+x]
		}
	}
}

// transformCoeffsToSamplesInto 按指定VarDCT变换类型将变换系数逆变换为空间样本写入目标切片
// 入参: coeffs 输入变换系数切片, out 输出空间样本切片, dctType 变长DCT类型编号, scratch 可选复用的临时工作缓冲
func transformCoeffsToSamplesInto(coeffs, out []float64, dctType int, scratch []float64) {
	info := dctTypes[dctType]
	if info.isLargeDCT {
		idct2DInto(coeffs, out, info.rows, info.cols, scratch)
		return
	}
	switch dctType {
	case dct2x2:
		copy(out[:64], coeffs[:64])
		auxIDCT2x2(out[:64], 8, 2)
		auxIDCT2x2(out[:64], 8, 4)
		auxIDCT2x2(out[:64], 8, 8)
	case dct4x4:
		var dcs [64]float64
		copy(dcs[:], coeffs[:64])
		auxIDCT2x2(dcs[:], 8, 2)
		var sub, sp [16]float64
		for y := range 2 {
			for x := range 2 {
				sub[0] = dcs[y*8+x]
				for iy := range 4 {
					startX := 0
					if iy == 0 {
						startX = 1
					}
					for ix := startX; ix < 4; ix++ {
						sub[iy*4+ix] = coeffs[(y+iy*2)*8+(x+ix*2)]
					}
				}
				idct2DInto(sub[:], sp[:], 4, 4, nil)
				for iy := range 4 {
					for ix := range 4 {
						out[(4*y+iy)*8+(4*x+ix)] = sp[iy*4+ix]
					}
				}
			}
		}
	case dctHornuss:
		var dcs [64]float64
		copy(dcs[:], coeffs[:64])
		auxIDCT2x2(dcs[:], 8, 2)
		for y := range 2 {
			for x := range 2 {
				blockLF := dcs[y*8+x]
				resSum := 0.0
				for iy := range 4 {
					startX := 0
					if iy == 0 {
						startX = 1
					}
					for ix := startX; ix < 4; ix++ {
						resSum += coeffs[(y+iy*2)*8+(x+ix*2)]
					}
				}
				center := blockLF - resSum/16.0
				out[(4*y+1)*8+(4*x+1)] = center
				for iy := range 4 {
					for ix := range 4 {
						if ix == 1 && iy == 1 {
							continue
						}
						out[(4*y+iy)*8+(4*x+ix)] = coeffs[(y+iy*2)*8+(x+ix*2)] + center
					}
				}
				out[(4*y)*8+(4*x)] = coeffs[(y+2)*8+(x+2)] + center
			}
		}
	case dct8x4:
		c0 := coeffs[0]
		c1 := coeffs[8]
		dcs := [2]float64{c0 + c1, c0 - c1}
		var sub, sp [32]float64
		for x := range 2 {
			sub[0] = dcs[x]
			for iy := range 4 {
				startX := 0
				if iy == 0 {
					startX = 1
				}
				for ix := startX; ix < 8; ix++ {
					sub[iy*8+ix] = coeffs[(x+iy*2)*8+ix]
				}
			}
			idct2DInto(sub[:], sp[:], 8, 4, nil)
			for iy := range 8 {
				for ix := range 4 {
					out[iy*8+x*4+ix] = sp[iy*4+ix]
				}
			}
		}
	case dct4x8:
		c0 := coeffs[0]
		c1 := coeffs[8]
		dcs := [2]float64{c0 + c1, c0 - c1}
		var sub, sp [32]float64
		for y := range 2 {
			sub[0] = dcs[y]
			for iy := range 4 {
				startX := 0
				if iy == 0 {
					startX = 1
				}
				for ix := startX; ix < 8; ix++ {
					sub[iy*8+ix] = coeffs[(y+iy*2)*8+ix]
				}
			}
			idct2DInto(sub[:], sp[:], 4, 8, nil)
			for iy := range 4 {
				for ix := range 8 {
					out[(y*4+iy)*8+ix] = sp[iy*8+ix]
				}
			}
		}
	default:
		n := dctType - dctAFV0
		flipX := n & 1
		flipY := n >> 1
		var cAFV [16]float64
		cAFV[0] = (coeffs[0] + coeffs[8] + coeffs[1]) * 4.0
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 4; ix++ {
				cAFV[iy*4+ix] = coeffs[(iy*2)*8+(ix*2)]
			}
		}
		var sAFV [16]float64
		for iy := range 4 {
			for ix := range 4 {
				sum := 0.0
				pos := iy*4 + ix
				for j := range 16 {
					sum += cAFV[j] * afvBasis[j][pos]
				}
				sAFV[pos] = sum
			}
		}
		for iy := range 4 {
			sy := iy
			if flipY == 1 {
				sy = 3 - iy
			}
			for ix := range 4 {
				sx := ix
				if flipX == 1 {
					sx = 3 - ix
				}
				out[(flipY*4+iy)*8+(flipX*4+ix)] = sAFV[sy*4+sx]
			}
		}
		var c44, s44 [16]float64
		c44[0] = coeffs[0] - coeffs[1] + coeffs[8]
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 4; ix++ {
				c44[iy*4+ix] = coeffs[(iy*2)*8+(ix*2+1)]
			}
		}
		idct2DInto(c44[:], s44[:], 4, 4, nil)
		offX := 4
		if flipX == 1 {
			offX = 0
		}
		for iy := range 4 {
			for ix := range 4 {
				out[(flipY*4+iy)*8+(offX+ix)] = s44[iy*4+ix]
			}
		}
		var c48, s48 [32]float64
		c48[0] = coeffs[0] - coeffs[8]
		for iy := range 4 {
			startX := 0
			if iy == 0 {
				startX = 1
			}
			for ix := startX; ix < 8; ix++ {
				c48[iy*8+ix] = coeffs[(1+iy*2)*8+ix]
			}
		}
		idct2DInto(c48[:], s48[:], 4, 8, nil)
		offY := 4
		if flipY == 1 {
			offY = 0
		}
		for iy := range 4 {
			for ix := range 8 {
				out[(offY+iy)*8+ix] = s48[iy*8+ix]
			}
		}
	}
}
