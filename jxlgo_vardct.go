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
	"encoding/binary"
	"image"
	"math"
	"math/bits"
	"sync"
)

// vardctMaxWorkBufCap等常量定义VarDCT工作区与系数块对象池的容量上限，防止超大单图缓冲常驻内存
const (
	vardctMaxWorkBufCap  = 4096
	vardctMaxScratchCap  = 12288
	vardctMaxNZGridCap   = 16384
	vardctSlabSize       = 16384
	vardctMaxSlabCap     = 65536
	vardctF64PoolMinBits = 10
	vardctF64PoolMaxBits = 20
	vardctF64PoolBuckets = vardctF64PoolMaxBits - vardctF64PoolMinBits + 1
	vardctF64PoolMaxLen  = 1 << vardctF64PoolMaxBits
)

// defaultQuantOnce等变量保存按矩阵编号懒初始化的默认反量化矩阵缓存、工作区对象池与高频熵模型映射表
var (
	defaultQuantOnce         [17]sync.Once
	defaultQuantCached       [17][3][]float64
	defaultQuantCachedF32    [17][3][]float32
	defaultInvQuantCached    [17][3][]float64
	defaultInvQuantCachedF32 [17][3][]float32
	defaultQuantErr          [17]error

	vardctWorkPool   sync.Pool
	vardctNZGridPool sync.Pool
	vardctSlabPool   sync.Pool
	vardctF64Pools   [vardctF64PoolBuckets]sync.Pool

	defaultBlockCtxMapValues = []uint8{
		0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6,
		7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14,
		7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14,
	}

	coeffFreqContext = [64]int{
		0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
		15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22,
		23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26,
		27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30,
	}

	coeffNumNonzeroContext = [64]int{
		0, 0, 31, 62, 62, 93, 93, 93, 93, 123, 123, 123, 123,
		152, 152, 152, 152, 152, 152, 152, 152, 180, 180, 180, 180,
		180, 180, 180, 180, 180, 180, 180, 180, 206, 206, 206, 206,
		206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
		206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
		206, 206, 206,
	}
)

// vardctQuantizer 保存VarDCT帧的全局量化缩放因子与低频量化因子
type vardctQuantizer struct {
	globalScale uint32
	quantLF     uint32
}

// blockCtxMap 保存VarDCT块上下文映射表及其低频与量化字段阈值配置
type blockCtxMap struct {
	lfThresholds [3][]int32
	qfThresholds []int32
	ctxMap       []uint8
	numBlockCtx  int
}

// lfChannelCorr 保存VarDCT低频与高频通道间色彩相关性基础参数
type lfChannelCorr struct {
	colourFactor uint32
	baseCorrX    float32
	baseCorrB    float32
	xFactorLF    uint8
	bFactorLF    uint8
}

// dequantMatrices 保存17种VarDCT变换类型的三通道反量化矩阵及原始8x8整数表
type dequantMatrices struct {
	mats       [17][3][]float64
	invMats    [17][3][]float64
	matsF32    [17][3][]float32
	invMatsF32 [17][3][]float32
	rawMats    [3][64]int32
	hasRaw     bool
}

// hfPassData 保存单个VarDCT高频Pass的系数扫描顺序表与熵解码器
type hfPassData struct {
	orders [13][3][]uint32
	ed     *entropyDecoder
}

// vardctBlockMeta 保存VarDCT网格中每个8x8单元所属变长块的变换类型、高频量化乘数与起始块标记
type vardctBlockMeta struct {
	dctType uint8
	hfMul   int32
	isStart bool
}

// vardctFrameData 保存VarDCT帧编解码过程中的量化参数、低频平面、变长块布局、相关性映射与高频系数缓冲
type vardctFrameData struct {
	quantizer     vardctQuantizer
	bctx          blockCtxMap
	corr          lfChannelCorr
	dequant       *dequantMatrices
	numPresets    int
	hfPasses      []hfPassData
	lfDequant     [3]float32
	lfQuant       [3][]int32
	lfPlanes      [3][]float64
	lfBlocksW     [3]int
	lfBlocksH     [3]int
	blocksW       int
	blocksH       int
	blockMeta     []vardctBlockMeta
	xFromY        []int32
	bFromY        []int32
	corrW         int
	corrH         int
	sharpness     []int32
	sigmaMap      []float32
	blockCoeffs   [3][][]int32
	blockBounds   [3][]uint16
	chanHShift    [3]int
	chanVShift    [3]int
	anySub        bool
	lfExtraPrec   uint8
	coeffInitOnce sync.Once
	slabMu        sync.Mutex
	coeffSlabs    []*int32Buf
}

// vardctReconstructWork 保存单分组VarDCT逆变换重建阶段可复用的临时工作缓冲集合
type vardctReconstructWork struct {
	dcBuf        [3][]float64
	dcBuf32      [3][]float32
	lfBuf        []float64
	sampBuf      []float64
	sampBuf32    []float32
	subCoeffBuf  []float64
	subSampBuf   []float64
	dctScratch   []float64
	dctScratch32 []float32
}

// vardctNZGridWork 保存单个VarDCT高频分组解码阶段可复用的三通道非零计数预测网格
type vardctNZGridWork struct {
	grid [3][]int
}

// int32Buf 包装高频量化系数大块切片指针以避免sync.Pool装箱逃逸
type int32Buf struct {
	data []int32
}

// float64Buf 包装VarDCT编码阶段连续双精度系数缓冲指针以避免sync.Pool装箱逃逸
type float64Buf struct {
	data []float64
}

// vardctInt32SlabAlloc 为单个编码工作线程提供无锁连续int32系数切片分配器
type vardctInt32SlabAlloc struct {
	cur   *int32Buf
	pos   int
	slabs []*int32Buf
}

// vardctFusedReconCtx 保存单Pass VarDCT分组融合解码与重建所需的共享只读参数与输出平面目标
type vardctFusedReconCtx struct {
	planes          [3][]float32
	ws              [3]int
	hs              [3]int
	oxCh            [3]int
	oyCh            [3]int
	useLocal        bool
	ox              int
	oy              int
	roiW            int
	roiH            int
	invGS           float64
	qmScale         [3]float64
	biasLUT32       [3][129]float32
	qbnF32          float32
	invColourFactor float64
}

// getVarDCTWork 从对象池获取单分组VarDCT逆变换工作区缓冲
// 返回: *vardctReconstructWork 可复用的工作区指针
func getVarDCTWork() *vardctReconstructWork {
	if w, ok := vardctWorkPool.Get().(*vardctReconstructWork); ok {
		return w
	}
	return &vardctReconstructWork{}
}

// putVarDCTWork 按容量上限裁剪后将单分组VarDCT逆变换工作区归还对象池
// 入参: w 待归还的工作区指针
func putVarDCTWork(w *vardctReconstructWork) {
	for c := range 3 {
		if cap(w.dcBuf[c]) > vardctMaxWorkBufCap {
			w.dcBuf[c] = nil
		}
		if cap(w.dcBuf32[c]) > vardctMaxWorkBufCap {
			w.dcBuf32[c] = nil
		}
	}
	if cap(w.lfBuf) > vardctMaxWorkBufCap {
		w.lfBuf = nil
	}
	if cap(w.sampBuf) > vardctMaxWorkBufCap {
		w.sampBuf = nil
	}
	if cap(w.sampBuf32) > vardctMaxWorkBufCap {
		w.sampBuf32 = nil
	}
	if cap(w.subCoeffBuf) > vardctMaxWorkBufCap {
		w.subCoeffBuf = nil
	}
	if cap(w.subSampBuf) > vardctMaxWorkBufCap {
		w.subSampBuf = nil
	}
	if cap(w.dctScratch) > vardctMaxScratchCap {
		w.dctScratch = nil
	}
	if cap(w.dctScratch32) > vardctMaxScratchCap {
		w.dctScratch32 = nil
	}
	vardctWorkPool.Put(w)
}

// getVarDCTNZGrid 从对象池获取三通道非零计数预测网格工作区
// 返回: *vardctNZGridWork 可复用的预测网格工作区指针
func getVarDCTNZGrid() *vardctNZGridWork {
	if w, ok := vardctNZGridPool.Get().(*vardctNZGridWork); ok {
		return w
	}
	return &vardctNZGridWork{}
}

// putVarDCTNZGrid 按容量上限裁剪后将非零计数预测网格归还对象池
// 入参: w 待归还的预测网格工作区指针
func putVarDCTNZGrid(w *vardctNZGridWork) {
	for c := range 3 {
		if cap(w.grid[c]) > vardctMaxNZGridCap {
			w.grid[c] = nil
		}
	}
	vardctNZGridPool.Put(w)
}

// getVarDCTInt32Slab 从对象池获取或分配不少于need长度并已清零的高频系数大块缓冲
// 入参: need 所需最小int32元素数量
// 返回: *int32Buf 已清零的系数大块缓冲指针
func getVarDCTInt32Slab(need int) *int32Buf {
	if need <= vardctMaxSlabCap {
		if b, ok := vardctSlabPool.Get().(*int32Buf); ok && cap(b.data) >= need {
			b.data = b.data[:cap(b.data)]
			clear(b.data)
			return b
		}
	}
	return &int32Buf{data: make([]int32, need)}
}

// getVarDCTInt32SlabRaw 从对象池获取或分配不少于need长度的未清零高频系数大块缓冲，供调用方完整覆写
// 入参: need 所需最小int32元素数量
// 返回: *int32Buf 可用的系数大块缓冲指针
func getVarDCTInt32SlabRaw(need int) *int32Buf {
	if need <= vardctMaxSlabCap {
		if b, ok := vardctSlabPool.Get().(*int32Buf); ok {
			if cap(b.data) >= need {
				b.data = b.data[:cap(b.data)]
				return b
			}
			vardctSlabPool.Put(b)
		}
	}
	return &int32Buf{data: make([]int32, need)}
}

// vardctF64Bucket 计算双精度切片长度对应的对象池分桶编号，超出上限返回-1
// 入参: n 双精度元素数量
// 返回: int 分桶索引（-1表示不可池化）
func vardctF64Bucket(n int) int {
	if n <= 0 || n > vardctF64PoolMaxLen {
		return -1
	}
	b := bits.Len(uint(n - 1))
	if b < vardctF64PoolMinBits {
		return 0
	}
	return b - vardctF64PoolMinBits
}

// getVarDCTF64Slab 从分桶对象池获取或分配长度为n的连续双精度缓冲
// 入参: n 所需双精度元素数量
// 返回: *float64Buf 可用的双精度缓冲指针
func getVarDCTF64Slab(n int) *float64Buf {
	if idx := vardctF64Bucket(n); idx >= 0 {
		if b, ok := vardctF64Pools[idx].Get().(*float64Buf); ok {
			if cap(b.data) >= n {
				b.data = b.data[:n]
				return b
			}
			vardctF64Pools[idx].Put(b)
		}
		bucketCap := 1 << (vardctF64PoolMinBits + idx)
		buf := make([]float64, bucketCap)
		return &float64Buf{data: buf[:n]}
	}
	return &float64Buf{data: make([]float64, n)}
}

// putVarDCTF64Slab 按容量上限将双精度连续缓冲归还对应分桶对象池
// 入参: b 待归还的双精度缓冲指针
func putVarDCTF64Slab(b *float64Buf) {
	if b == nil {
		return
	}
	c := cap(b.data)
	if idx := vardctF64Bucket(c); idx >= 0 && c == 1<<(vardctF64PoolMinBits+idx) {
		b.data = b.data[:c]
		vardctF64Pools[idx].Put(b)
	}
}

// readQuantizer 从码流读取VarDCT帧量化器参数
// 入参: br 位流读取器
// 返回: vardctQuantizer 读取的量化器参数, error 位流读取错误
func readQuantizer(br *bitReader) (vardctQuantizer, error) {
	gs, err := br.readU32(1, 11, 2049, 11, 4097, 12, 8193, 16)
	if err != nil {
		return vardctQuantizer{}, err
	}
	qlf, err := br.readU32(16, 0, 1, 5, 1, 8, 1, 16)
	if err != nil {
		return vardctQuantizer{}, err
	}
	return vardctQuantizer{globalScale: gs, quantLF: qlf}, nil
}

// readBlockCtxMap 从码流读取VarDCT块上下文映射配置及阈值表
// 入参: br 位流读取器
// 返回: blockCtxMap 解析后的块上下文映射, error 读取或格式校验错误
func readBlockCtxMap(br *bitReader) (blockCtxMap, error) {
	isDefault, err := br.readBool()
	if err != nil {
		return blockCtxMap{}, err
	}
	if isDefault {
		return blockCtxMap{
			ctxMap:      defaultBlockCtxMapValues,
			numBlockCtx: 15,
		}, nil
	}
	var bcm blockCtxMap
	for i := range 3 {
		n, err := br.readBits(4)
		if err != nil {
			return bcm, err
		}
		if n > 0 {
			bcm.lfThresholds[i] = make([]int32, n)
			for j := range n {
				v, err := br.readU32(0, 4, 16, 8, 272, 16, 65808, 32)
				if err != nil {
					return bcm, err
				}
				bcm.lfThresholds[i][j] = unpackSigned(v)
			}
		}
	}
	nqf, err := br.readBits(4)
	if err != nil {
		return bcm, err
	}
	if nqf > 0 {
		bcm.qfThresholds = make([]int32, nqf)
		for i := range nqf {
			v, err := br.readU32(0, 2, 4, 3, 12, 5, 44, 8)
			if err != nil {
				return bcm, err
			}
			bcm.qfThresholds[i] = int32(1 + v)
		}
	}
	bsize := 39 * (len(bcm.qfThresholds) + 1) * (len(bcm.lfThresholds[0]) + 1) * (len(bcm.lfThresholds[1]) + 1) * (len(bcm.lfThresholds[2]) + 1)
	if bsize > 39*64 {
		return bcm, formatErr("vardct", "block_ctx_map size exceeds 39*64")
	}
	cm, numC, err := readContextMap(br, bsize, true)
	if err != nil {
		return bcm, err
	}
	if numC > 16 {
		return bcm, formatErr("vardct", "block_ctx_map clusters exceeds 16")
	}
	bcm.ctxMap = cm
	bcm.numBlockCtx = numC
	return bcm, nil
}

// readLFChannelCorr 从码流读取VarDCT低频与高频通道间相关性参数
// 入参: br 位流读取器
// 返回: lfChannelCorr 解析后的通道相关性参数, error 位流读取错误
func readLFChannelCorr(br *bitReader) (lfChannelCorr, error) {
	corr := lfChannelCorr{
		colourFactor: 84,
		baseCorrX:    0.0,
		baseCorrB:    1.0,
		xFactorLF:    128,
		bFactorLF:    128,
	}
	allDef, err := br.readBool()
	if err != nil {
		return corr, err
	}
	if allDef {
		return corr, nil
	}
	corr.colourFactor, err = br.readU32(84, 0, 256, 0, 2, 8, 258, 16)
	if err != nil {
		return corr, err
	}
	if corr.colourFactor < 2 {
		return corr, formatErr("vardct", "invalid colour_factor")
	}
	corr.baseCorrX, err = br.readF16()
	if err != nil {
		return corr, err
	}
	corr.baseCorrB, err = br.readF16()
	if err != nil {
		return corr, err
	}
	if math.Abs(float64(corr.baseCorrX)) > 4.0 || math.Abs(float64(corr.baseCorrB)) > 4.0 {
		return corr, formatErr("vardct", "base_correlation out of range")
	}
	xf, err := br.readBits(8)
	if err != nil {
		return corr, err
	}
	bf, err := br.readBits(8)
	if err != nil {
		return corr, err
	}
	corr.xFactorLF = uint8(xf)
	corr.bFactorLF = uint8(bf)
	return corr, nil
}

// quantMult 将量化频带比例参数转换为正值倍率因子
// 入参: v 频带调整参数
// 返回: float64 对应的正向缩放倍率
func quantMult(v float64) float64 {
	if v > 0 {
		return 1.0 + v
	}
	return 1.0 / (1.0 - v)
}

// quantInterpolate 在对数域内对量化频带权重执行分段几何插值
// 入参: pos 当前归一化频率位置, maxVal 最大频率范围值, bands 各频带基准权重切片
// 返回: float64 插值得到的频率权重
func quantInterpolate(pos, maxVal float64, bands []float64) float64 {
	if len(bands) == 1 {
		return bands[0]
	}
	scaledPos := pos * float64(len(bands)-1) / maxVal
	scaledIdx := int(math.Floor(scaledPos))
	if scaledIdx < 0 {
		scaledIdx = 0
	}
	if scaledIdx >= len(bands)-1 {
		return bands[len(bands)-1]
	}
	frac := scaledPos - float64(scaledIdx)
	a := bands[scaledIdx]
	b := bands[scaledIdx+1]
	return a * math.Pow(b/a, frac)
}

// getDCTQuantWeights 根据径向频带参数生成指定尺寸DCT矩阵的量化权重表
// 入参: params 频带基准与倍率参数切片, cols 矩阵列数, rows 矩阵行数
// 返回: []float64 生成的量化权重矩阵, error 非正频带权重错误
func getDCTQuantWeights(params []float64, cols, rows int) ([]float64, error) {
	bands := make([]float64, len(params))
	bands[0] = params[0]
	if bands[0] <= 0 {
		return nil, formatErr("vardct", "non-positive quant band")
	}
	for i := 1; i < len(params); i++ {
		bands[i] = bands[i-1] * quantMult(params[i])
		if bands[i] <= 0 {
			return nil, formatErr("vardct", "non-positive quant band")
		}
	}
	weights := make([]float64, cols*rows)
	invX := 1.0 / float64(cols-1)
	invY := 1.0 / float64(rows-1)
	maxDist := math.Sqrt2 + 1e-6
	for y := range rows {
		dy := float64(y) * invY
		for x := range cols {
			dx := float64(x) * invX
			dist := math.Sqrt(dx*dx + dy*dy)
			weights[y*cols+x] = quantInterpolate(dist, maxDist, bands)
		}
	}
	return weights, nil
}

// invertWeights 对量化权重矩阵逐元素取倒数以得到反量化矩阵
// 入参: weights 量化权重切片
// 返回: []float64 反量化步长矩阵, error 无效权重值错误
func invertWeights(weights []float64) ([]float64, error) {
	out := make([]float64, len(weights))
	for i, w := range weights {
		if w < 1e-8 || w > 1e8 || math.IsNaN(w) || math.IsInf(w, 0) {
			return nil, formatErr("vardct", "invalid dequant weight")
		}
		out[i] = 1.0 / w
	}
	return out, nil
}

// makeQuantSeq 将首频带基准值与共享衰减序列拼接为完整量化参数切片
// 入参: first 首频带基准权重, seq 后续频带倍率序列
// 返回: []float64 拼接后的完整参数切片
func makeQuantSeq(first float64, seq []float64) []float64 {
	out := make([]float64, 1+len(seq))
	out[0] = first
	copy(out[1:], seq)
	return out
}

// buildDefaultQuantMatrix 按JXL标准预设参数构建指定编号的默认三通道反量化矩阵
// 入参: idx 量化矩阵类型编号（0至16）
// 返回: [3][]float64 三通道反量化矩阵, error 矩阵构建错误
func buildDefaultQuantMatrix(idx int) ([3][]float64, error) {
	rows, cols := quantMatrixDims[idx][0], quantMatrixDims[idx][1]
	switch idx {
	case 0:
		dp := [3][]float64{
			{3150.0, 0.0, -0.4, -0.4, -0.4, -2.0},
			{560.0, 0.0, -0.3, -0.3, -0.3, -0.3},
			{512.0, -2.0, -1.0, 0.0, -1.0, -2.0},
		}
		return buildModeDCT(dp, cols, rows)
	case 1:
		p := [3][3]float64{{280.0, 3160.0, 3160.0}, {60.0, 864.0, 864.0}, {18.0, 200.0, 200.0}}
		return buildModeHornuss(p)
	case 2:
		p := [3][6]float64{
			{3840.0, 2560.0, 1280.0, 640.0, 480.0, 300.0},
			{960.0, 640.0, 320.0, 180.0, 140.0, 120.0},
			{640.0, 320.0, 128.0, 64.0, 32.0, 16.0},
		}
		return buildModeDCT2(p)
	case 3:
		p := [3][2]float64{{1.0, 1.0}, {1.0, 1.0}, {1.0, 1.0}}
		return buildModeDCT4(defaultDCT4x4Params, p)
	case 4:
		dp := [3][]float64{
			{8996.8725711814115328, -1.3000777393353804, -0.49424529824571225, -0.439093774457103443, -0.6350101832695744, -0.90177264050827612, -1.6162099239887414},
			{3191.48366296844234752, -0.67424582104194355, -0.80745813428471001, -0.44925837484843441, -0.35865440981033403, -0.31322389111877305, -0.37615025315725483},
			{1157.50408145487200256, -2.0531423165804414, -1.4, -0.50687130033378396, -0.42708730624733904, -1.4856834539296244, -4.9209142884401604},
		}
		return buildModeDCT(dp, cols, rows)
	case 5:
		dp := [3][]float64{
			{15718.40830982518931456, -1.025, -0.98, -0.9012, -0.4, -0.48819395464, -0.421064, -0.27},
			{7305.7636810695983104, -0.8041958212306401, -0.7633036457487539, -0.55660379990111464, -0.49785304658857626, -0.43699592683512467, -0.40180866526242109, -0.27321683125358037},
			{3803.53173721215041536, -3.060733579805728, -2.0413270132490346, -2.0235650159727417, -0.5495389509954993, -0.4, -0.4, -0.3},
		}
		return buildModeDCT(dp, cols, rows)
	case 6:
		dp := [3][]float64{
			{7240.7734393502, -0.7, -0.7, -0.2, -0.2, -0.2, -0.5},
			{1448.15468787004, -0.5, -0.5, -0.5, -0.2, -0.2, -0.2},
			{506.854140754517, -1.4, -0.2, -0.5, -0.5, -1.5, -3.6},
		}
		return buildModeDCT(dp, cols, rows)
	case 7:
		dp := [3][]float64{
			{16283.2494710648897, -1.7812845336559429, -1.6309059012653515, -1.0382179034313539, -0.85, -0.7, -0.9, -1.2360638576849587},
			{5089.15750884921511936, -0.320049391452786891, -0.35362849922161446, -0.303400000000000003, -0.61, -0.5, -0.5, -0.6},
			{3397.77603275308720128, -0.321327362693153371, -0.34507619223117997, -0.703400000000000003, -0.9, -1.0, -1.0, -1.1754605576265209},
		}
		return buildModeDCT(dp, cols, rows)
	case 8:
		dp := [3][]float64{
			{13844.97076442300573, -0.97113799999999995, -0.658, -0.42026, -0.22712, -0.2206, -0.226, -0.6},
			{4798.964084220744293, -0.61125308982767057, -0.83770786552491361, -0.79014862079498627, -0.2692727459704829, -0.38272769465388551, -0.22924222653091453, -0.20719098826199578},
			{1807.236946760964614, -1.2, -1.2, -0.7, -0.7, -0.7, -0.4, -0.5},
		}
		return buildModeDCT(dp, cols, rows)
	case 9:
		p := [3]float64{1.0, 1.0, 1.0}
		return buildModeDCT4x8(defaultDCT4x8Params, p)
	case 10:
		p := [3][9]float64{
			{3072, 3072, 256, 256, 256, 414, 0.0, 0.0, 0.0},
			{1024, 1024, 50.0, 50.0, 50.0, 58, 0.0, 0.0, 0.0},
			{384, 384, 12.0, 12.0, 12.0, 22, -0.25, -0.25, -0.25},
		}
		return buildModeAFV(defaultDCT4x8Params, defaultDCT4x4Params, p)
	case 11:
		dp := [3][]float64{
			makeQuantSeq(23966.1665298448605, quantSeqA),
			makeQuantSeq(8380.19148390090414, quantSeqB),
			makeQuantSeq(4493.02378009847706, quantSeqC),
		}
		return buildModeDCT(dp, cols, rows)
	case 12:
		dp := [3][]float64{
			makeQuantSeq(15358.89804933239925, quantSeqA),
			makeQuantSeq(5597.360516150652990, quantSeqB),
			makeQuantSeq(2919.961618960011210, quantSeqC),
		}
		return buildModeDCT(dp, cols, rows)
	case 13:
		dp := [3][]float64{
			makeQuantSeq(47932.3330596897210, quantSeqA),
			makeQuantSeq(16760.38296780180828, quantSeqB),
			makeQuantSeq(8986.04756019695412, quantSeqC),
		}
		return buildModeDCT(dp, cols, rows)
	case 14:
		dp := [3][]float64{
			makeQuantSeq(30717.7960986647985, quantSeqA),
			makeQuantSeq(11194.72103230130598, quantSeqB),
			makeQuantSeq(5839.92323792002242, quantSeqC),
		}
		return buildModeDCT(dp, cols, rows)
	case 15:
		dp := [3][]float64{
			makeQuantSeq(95864.6661193794420, quantSeqA),
			makeQuantSeq(33520.76593560361656, quantSeqB),
			makeQuantSeq(17972.09512039390824, quantSeqC),
		}
		return buildModeDCT(dp, cols, rows)
	default:
		dp := [3][]float64{
			makeQuantSeq(61435.5921973295970, quantSeqA),
			makeQuantSeq(22389.44206460261196, quantSeqB),
			makeQuantSeq(11679.84647584004484, quantSeqC),
		}
		return buildModeDCT(dp, cols, rows)
	}
}

// buildModeDCT 按标准径向DCT权重模式构建三通道反量化矩阵
// 入参: dp 三通道径向频带参数, cols 矩阵列数, rows 矩阵行数
// 返回: [3][]float64 三通道反量化矩阵, error 权重计算错误
func buildModeDCT(dp [3][]float64, cols, rows int) ([3][]float64, error) {
	var res [3][]float64
	for c := range 3 {
		w, err := getDCTQuantWeights(dp[c], cols, rows)
		if err != nil {
			return res, err
		}
		res[c], err = invertWeights(w)
		if err != nil {
			return res, err
		}
	}
	return res, nil
}

// buildModeHornuss 按Hornuss变换模式构建8x8三通道反量化矩阵
// 入参: p 三通道Hornuss三段权重参数
// 返回: [3][]float64 三通道反量化矩阵, error 权重计算错误
func buildModeHornuss(p [3][3]float64) ([3][]float64, error) {
	var res [3][]float64
	for c := range 3 {
		w := make([]float64, 64)
		for i := range 64 {
			w[i] = p[c][0]
		}
		w[0] = 1.0
		w[1] = p[c][1]
		w[8] = p[c][1]
		w[9] = p[c][2]
		var err error
		res[c], err = invertWeights(w)
		if err != nil {
			return res, err
		}
	}
	return res, nil
}

// buildModeDCT2 按DCT2x2分层模式构建8x8三通道反量化矩阵
// 入参: p 三通道DCT2x2六段权重参数
// 返回: [3][]float64 三通道反量化矩阵, error 权重计算错误
func buildModeDCT2(p [3][6]float64) ([3][]float64, error) {
	var res [3][]float64
	for c := range 3 {
		w := make([]float64, 64)
		w[0] = 1.0
		w[1] = p[c][0]
		w[8] = p[c][0]
		w[9] = p[c][1]
		for y := range 2 {
			for x := 2; x < 4; x++ {
				w[y*8+x] = p[c][2]
				w[x*8+y] = p[c][2]
			}
		}
		for y := 2; y < 4; y++ {
			for x := 2; x < 4; x++ {
				w[y*8+x] = p[c][3]
			}
		}
		for y := range 4 {
			for x := 4; x < 8; x++ {
				w[y*8+x] = p[c][4]
				w[x*8+y] = p[c][4]
			}
		}
		for y := 4; y < 8; y++ {
			for x := 4; x < 8; x++ {
				w[y*8+x] = p[c][5]
			}
		}
		var err error
		res[c], err = invertWeights(w)
		if err != nil {
			return res, err
		}
	}
	return res, nil
}

// buildModeDCT4 按DCT4x4子块模式构建8x8三通道反量化矩阵
// 入参: dp 三通道4x4基础径向参数, p 三通道低频交叉项缩放参数
// 返回: [3][]float64 三通道反量化矩阵, error 权重计算错误
func buildModeDCT4(dp [3][]float64, p [3][2]float64) ([3][]float64, error) {
	var res [3][]float64
	for c := range 3 {
		w4, err := getDCTQuantWeights(dp[c], 4, 4)
		if err != nil {
			return res, err
		}
		w := make([]float64, 64)
		for y := range 8 {
			for x := range 8 {
				w[y*8+x] = w4[(y/2)*4+(x/2)]
			}
		}
		w[1] /= p[c][0]
		w[8] /= p[c][0]
		w[9] /= p[c][1]
		res[c], err = invertWeights(w)
		if err != nil {
			return res, err
		}
	}
	return res, nil
}

// buildModeDCT4x8 按DCT4x8矩形子块模式构建8x8三通道反量化矩阵
// 入参: dp 三通道4x8基础径向参数, p 三通道低频项缩放参数
// 返回: [3][]float64 三通道反量化矩阵, error 权重计算错误
func buildModeDCT4x8(dp [3][]float64, p [3]float64) ([3][]float64, error) {
	var res [3][]float64
	for c := range 3 {
		w48, err := getDCTQuantWeights(dp[c], 8, 4)
		if err != nil {
			return res, err
		}
		w := make([]float64, 64)
		for y := range 8 {
			for x := range 8 {
				w[y*8+x] = w48[(y/2)*8+x]
			}
		}
		w[8] /= p[c]
		res[c], err = invertWeights(w)
		if err != nil {
			return res, err
		}
	}
	return res, nil
}

// buildModeAFV 按AFV非对称子块变换模式组合4x8、4x4与AFV频带构建8x8三通道反量化矩阵
// 入参: dp48 三通道4x8径向参数, dp44 三通道4x4径向参数, p 三通道AFV低频与频带参数
// 返回: [3][]float64 三通道反量化矩阵, error 权重计算错误
func buildModeAFV(dp48 [3][]float64, dp44 [3][]float64, p [3][9]float64) ([3][]float64, error) {
	afvFreqs := [16]float64{
		0, 0, 0.8517778890324296, 5.37778436506804,
		0, 0, 4.734747904497923, 5.449245381693219,
		1.6598270267479331, 4, 7.275749096817861, 10.423227632456525,
		2.662932286148962, 7.630657783650829, 8.962388608184032, 12.97166202570235,
	}
	const lo = 0.8517778890324296
	const hi = 12.97166202570235
	var res [3][]float64
	for c := range 3 {
		w48, err := getDCTQuantWeights(dp48[c], 8, 4)
		if err != nil {
			return res, err
		}
		w44, err := getDCTQuantWeights(dp44[c], 4, 4)
		if err != nil {
			return res, err
		}
		bands := make([]float64, 4)
		bands[0] = p[c][5]
		if bands[0] <= 0 || math.IsNaN(bands[0]) || math.IsInf(bands[0], 0) {
			return res, formatErr("vardct", "non-positive AFV quant band")
		}
		for i := 1; i < 4; i++ {
			bands[i] = bands[i-1] * quantMult(p[c][i+5])
			if bands[i] <= 0 || math.IsNaN(bands[i]) || math.IsInf(bands[i], 0) {
				return res, formatErr("vardct", "non-positive AFV quant band")
			}
		}
		w := make([]float64, 64)
		w[0] = 1.0
		w[8] = p[c][0]
		w[1] = p[c][1]
		w[16] = p[c][2]
		w[2] = p[c][3]
		w[18] = p[c][4]
		for y := range 4 {
			for x := range 4 {
				if x < 2 && y < 2 {
					continue
				}
				val := quantInterpolate(afvFreqs[y*4+x]-lo, hi-lo+1e-6, bands)
				w[(2*y)*8+(2*x)] = val
			}
		}
		for y := range 4 {
			for x := range 8 {
				if x == 0 && y == 0 {
					continue
				}
				w[(2*y+1)*8+x] = w48[y*8+x]
			}
		}
		for y := range 4 {
			for x := range 4 {
				if x == 0 && y == 0 {
					continue
				}
				w[(2*y)*8+(2*x+1)] = w44[y*4+x]
			}
		}
		res[c], err = invertWeights(w)
		if err != nil {
			return res, err
		}
	}
	return res, nil
}

// readDctParams 从码流读取三通道自定义DCT径向量化频带参数
// 入参: br 位流读取器
// 返回: [3][]float64 三通道径向参数切片, error 位流读取错误
func readDctParams(br *bitReader) ([3][]float64, error) {
	var res [3][]float64
	npVal, err := br.readBits(4)
	if err != nil {
		return res, err
	}
	np := int(npVal) + 1
	for c := range 3 {
		res[c] = make([]float64, np)
		for i := range np {
			f, err := br.readF16()
			if err != nil {
				return res, err
			}
			if i == 0 && f < 1e-8 {
				return res, formatErr("vardct", "invalid dct dequant base parameter")
			}
			res[c][i] = float64(f)
		}
		res[c][0] *= 64.0
	}
	return res, nil
}

// getDefaultQuantMatrix 按矩阵编号细粒度懒初始化并返回只读共享的默认三通道反量化矩阵
// 入参: idx 量化矩阵类型编号（0至16）
// 返回: [3][]float64 默认三通道反量化矩阵, error 矩阵构建错误
func getDefaultQuantMatrix(idx int) ([3][]float64, error) {
	defaultQuantOnce[idx].Do(func() {
		m, err := buildDefaultQuantMatrix(idx)
		if err != nil {
			defaultQuantErr[idx] = err
			return
		}
		defaultQuantCached[idx] = m
		for c := range 3 {
			mf := make([]float32, len(m[c]))
			mi := make([]float64, len(m[c]))
			mif := make([]float32, len(m[c]))
			for i, v := range m[c] {
				mf[i] = float32(v)
				if v > 0 {
					inv := 1.0 / v
					mi[i] = inv
					mif[i] = float32(inv)
				}
			}
			defaultQuantCachedF32[idx][c] = mf
			defaultInvQuantCached[idx][c] = mi
			defaultInvQuantCachedF32[idx][c] = mif
		}
	})
	if defaultQuantErr[idx] != nil {
		return [3][]float64{}, defaultQuantErr[idx]
	}
	return defaultQuantCached[idx], nil
}

// readDequantMatrices 从码流解码全部17种VarDCT变换类型的反量化矩阵
// 入参: br 位流读取器, globalTree 全局Modular决策树, numLFGroups 帧内低频组总数
// 返回: *dequantMatrices 解码后的反量化矩阵集合, error 读取或解码错误
func readDequantMatrices(br *bitReader, globalTree *maTree, numLFGroups int) (*dequantMatrices, error) {
	return readDequantMatricesCtx(context.Background(), br, globalTree, numLFGroups)
}

// readDequantMatricesCtx 在上下文取消控制下从码流解码全部17种VarDCT变换类型的反量化矩阵
// 入参: ctx 用于取消控制的上下文, br 位流读取器, globalTree 全局Modular决策树, numLFGroups 帧内低频组总数
// 返回: *dequantMatrices 解码后的反量化矩阵集合, error 取消、读取或解码错误
func readDequantMatricesCtx(ctx context.Context, br *bitReader, globalTree *maTree, numLFGroups int) (*dequantMatrices, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dm := &dequantMatrices{}
	allDef, err := br.readBool()
	if err != nil {
		return nil, err
	}
	if allDef {
		return dm, nil
	}
	for idx := range 17 {
		modeVal, err := br.readBits(3)
		if err != nil {
			return nil, err
		}
		rows, cols := quantMatrixDims[idx][0], quantMatrixDims[idx][1]
		switch modeVal {
		case 0:
			continue
		case 1:
			if rows != 8 || cols != 8 {
				return nil, formatErr("vardct", "mode 1 dequant requires 8x8 matrix")
			}
			var p [3][3]float64
			for c := range 3 {
				for j := range 3 {
					f, err := br.readF16()
					if err != nil {
						return nil, err
					}
					if f < 1e-8 {
						return nil, formatErr("vardct", "invalid mode 1 dequant parameter")
					}
					p[c][j] = float64(f) * 64.0
				}
			}
			dm.mats[idx], err = buildModeHornuss(p)
		case 2:
			if rows != 8 || cols != 8 {
				return nil, formatErr("vardct", "mode 2 dequant requires 8x8 matrix")
			}
			var p [3][6]float64
			for c := range 3 {
				for j := range 6 {
					f, err := br.readF16()
					if err != nil {
						return nil, err
					}
					if f < 1e-8 {
						return nil, formatErr("vardct", "invalid mode 2 dequant parameter")
					}
					p[c][j] = float64(f) * 64.0
				}
			}
			dm.mats[idx], err = buildModeDCT2(p)
		case 3:
			if rows != 8 || cols != 8 {
				return nil, formatErr("vardct", "mode 3 dequant requires 8x8 matrix")
			}
			var p [3][2]float64
			for c := range 3 {
				for j := range 2 {
					f, err := br.readF16()
					if err != nil {
						return nil, err
					}
					if f < 1e-8 {
						return nil, formatErr("vardct", "invalid mode 3 dequant scale")
					}
					p[c][j] = float64(f)
				}
			}
			dp, err2 := readDctParams(br)
			if err2 != nil {
				return nil, err2
			}
			dm.mats[idx], err = buildModeDCT4(dp, p)
		case 4:
			if rows != 8 || cols != 8 {
				return nil, formatErr("vardct", "mode 4 dequant requires 8x8 matrix")
			}
			var p [3]float64
			for c := range 3 {
				f, err := br.readF16()
				if err != nil {
					return nil, err
				}
				if f < 1e-8 {
					return nil, formatErr("vardct", "invalid mode 4 dequant scale")
				}
				p[c] = float64(f)
			}
			dp, err2 := readDctParams(br)
			if err2 != nil {
				return nil, err2
			}
			dm.mats[idx], err = buildModeDCT4x8(dp, p)
		case 5:
			if rows != 8 || cols != 8 {
				return nil, formatErr("vardct", "mode 5 dequant requires 8x8 matrix")
			}
			var p [3][9]float64
			for c := range 3 {
				for j := range 9 {
					f, err := br.readF16()
					if err != nil {
						return nil, err
					}
					if j < 6 && f < 1e-8 {
						return nil, formatErr("vardct", "invalid mode 5 dequant parameter")
					}
					v := float64(f)
					if j < 6 {
						v *= 64.0
					}
					p[c][j] = v
				}
			}
			dp48, err2 := readDctParams(br)
			if err2 != nil {
				return nil, err2
			}
			dp44, err2 := readDctParams(br)
			if err2 != nil {
				return nil, err2
			}
			dm.mats[idx], err = buildModeAFV(dp48, dp44, p)
		case 6:
			dp, err2 := readDctParams(br)
			if err2 != nil {
				return nil, err2
			}
			dm.mats[idx], err = buildModeDCT(dp, cols, rows)
		case 7:
			denom, err2 := br.readF16()
			if err2 != nil {
				return nil, err2
			}
			if denom < 1e-8 {
				return nil, formatErr("vardct", "invalid mode 7 dequant denominator")
			}
			mi := &modularImage{
				channels: []modularChannel{
					{w: rows, h: cols},
					{w: rows, h: cols},
					{w: rows, h: cols},
				},
				wp:       defaultWPParams(),
				bitDepth: 8,
			}
			streamIdx := 1 + 3*numLFGroups + idx
			if err2 := decodeModularSubstreamCtx(ctx, br, mi, globalTree, streamIdx, 0, true); err2 != nil {
				return nil, err2
			}
			if len(mi.channels) < 3 {
				return nil, formatErr("vardct", "dequant matrix modular channel count < 3")
			}
			for c := range 3 {
				src := mi.channels[c].data
				if len(src) < cols*rows {
					return nil, formatErr("vardct", "dequant matrix modular data truncated")
				}
				mat := make([]float64, cols*rows)
				if rows == cols {
					for i := range mat {
						if src[i] <= 0 {
							return nil, formatErr("vardct", "non-positive raw dequant matrix entry")
						}
						mat[i] = float64(src[i]) * float64(denom)
					}
				} else {
					for y := range rows {
						for x := range cols {
							v := src[x*rows+y]
							if v <= 0 {
								return nil, formatErr("vardct", "non-positive raw dequant matrix entry")
							}
							mat[y*cols+x] = float64(v) * float64(denom)
						}
					}
				}
				for i := range mat {
					if mat[i] < 1e-8 || mat[i] > 1e8 {
						return nil, formatErr("vardct", "dequant matrix entry out of range")
					}
				}
				dm.mats[idx][c] = mat
				if idx == 0 && len(src) == 64 {
					copy(dm.rawMats[c][:], src)
					dm.hasRaw = true
				}
			}
		}
		if err != nil {
			return nil, err
		}
		for c := range 3 {
			if m := dm.mats[idx][c]; m != nil {
				mf := make([]float32, len(m))
				for i, v := range m {
					mf[i] = float32(v)
				}
				dm.matsF32[idx][c] = mf
			}
		}
	}
	return dm, nil
}

// readHFPass 在上下文取消控制下读取单个高频Pass的系数置换顺序与高频熵解码器
// 入参: ctx 用于取消控制的上下文, br 位流读取器, numPresets 高频预设数量, numBlockCtx 块上下文数量
// 返回: hfPassData 解码后的高频Pass数据, error 取消或解码错误
func readHFPass(ctx context.Context, br *bitReader, numPresets, numBlockCtx int) (hfPassData, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return hfPassData{}, err
	}
	var hp hfPassData
	usedOrders, err := br.readU32(0x5f, 0, 0x13, 0, 0x00, 0, 0, 13)
	if err != nil {
		return hp, err
	}
	var edOrd *entropyDecoder
	if usedOrders != 0 {
		edOrd, err = newEntropyDecoderCtx(ctx, br, 8)
		if err != nil {
			return hp, err
		}
		defer edOrd.release()
	}
	for b := range 13 {
		if usedOrders&(1<<b) == 0 {
			continue
		}
		if err := ctx.Err(); err != nil {
			return hp, err
		}
		nat := naturalCoeffOrder(b)
		sz := len(nat)
		for c := range 3 {
			if err := ctx.Err(); err != nil {
				return hp, err
			}
			perm, err := readPermutation(br, edOrd, sz, sz/64)
			if err != nil {
				return hp, err
			}
			ord := make([]uint32, sz)
			for i := range sz {
				ord[i] = nat[perm[i]]
			}
			hp.orders[b][c] = ord
		}
	}
	if edOrd != nil {
		if err := edOrd.finish(br); err != nil {
			return hp, err
		}
	}
	hi1, p1 := bits.Mul64(495, uint64(numPresets))
	hi2, numDist64 := bits.Mul64(p1, uint64(numBlockCtx))
	if hi1 != 0 || hi2 != 0 || numDist64 > uint64(int(^uint(0)>>1)) {
		return hp, formatErr("vardct", "HF pass context count overflow")
	}
	hp.ed, err = newEntropyDecoderCtx(ctx, br, int(numDist64))
	if err != nil {
		return hp, err
	}
	return hp, nil
}

// computeVarDCTChannelShifts 根据帧头JPEG上采样设置计算三通道的水平与垂直色度子采样移位
// 入参: fh 当前帧头
// 返回: [3]int 各通道水平子采样移位, [3]int 各通道垂直子采样移位, bool 是否存在任意色度子采样
func computeVarDCTChannelShifts(fh *frameHeader) (hs, vs [3]int, anySub bool) {
	if !fh.doYCbCr {
		return hs, vs, false
	}
	var fhS, fvS [3]int
	maxH, maxV := 0, 0
	for c := range 3 {
		switch fh.jpegUpsampling[c] {
		case 1:
			fhS[c], fvS[c] = 1, 1
		case 2:
			fhS[c] = 1
		case 3:
			fvS[c] = 1
		}
		if fhS[c] > maxH {
			maxH = fhS[c]
		}
		if fvS[c] > maxV {
			maxV = fvS[c]
		}
	}
	for c := range 3 {
		hs[c] = maxH - fhS[c]
		vs[c] = maxV - fvS[c]
		if hs[c] > 0 || vs[c] > 0 {
			anySub = true
		}
	}
	return hs, vs, anySub
}

// initVarDCTFrameData 按帧尺寸与子采样配置分配并初始化VarDCT帧工作数据结构
// 入参: fh 当前帧头, lfDequant 三通道低频反量化乘数, q 帧量化器参数, bctx 块上下文映射, corr 通道相关性参数
// 返回: *vardctFrameData 初始化完成的VarDCT帧数据指针
func initVarDCTFrameData(fh *frameHeader, lfDequant [3]float32, q vardctQuantizer, bctx blockCtxMap, corr lfChannelCorr) *vardctFrameData {
	codedW, codedH := fh.codedSize()
	hs, vs, anySub := computeVarDCTChannelShifts(fh)
	maxHS := max(hs[0], max(hs[1], hs[2]))
	maxVS := max(vs[0], max(vs[1], vs[2]))
	bw := (codedW + 7) / 8
	bh := (codedH + 7) / 8
	if anySub {
		bw = ((bw + (1 << maxHS) - 1) >> maxHS) << maxHS
		bh = ((bh + (1 << maxVS) - 1) >> maxVS) << maxVS
	}
	vd := &vardctFrameData{
		quantizer:  q,
		bctx:       bctx,
		corr:       corr,
		lfDequant:  lfDequant,
		blocksW:    bw,
		blocksH:    bh,
		blockMeta:  make([]vardctBlockMeta, bw*bh),
		corrW:      (codedW + 63) / 64,
		corrH:      (codedH + 63) / 64,
		sharpness:  make([]int32, bw*bh),
		sigmaMap:   make([]float32, bw*bh),
		chanHShift: hs,
		chanVShift: vs,
		anySub:     anySub,
	}
	vd.xFromY = make([]int32, vd.corrW*vd.corrH)
	vd.bFromY = make([]int32, vd.corrW*vd.corrH)
	for c := range 3 {
		cw := bw >> hs[c]
		ch := bh >> vs[c]
		vd.lfBlocksW[c] = cw
		vd.lfBlocksH[c] = ch
		vd.lfQuant[c] = make([]int32, cw*ch)
		vd.lfPlanes[c] = make([]float64, cw*ch)
	}
	return vd
}

// ensureBlockCoeffs 在多Pass、编码或非融合路径首次写入交流系数前并发安全地懒分配整图系数指针表与非零包围盒数组
func (vd *vardctFrameData) ensureBlockCoeffs() {
	vd.coeffInitOnce.Do(func() {
		for c := range 3 {
			n := vd.lfBlocksW[c] * vd.lfBlocksH[c]
			vd.blockCoeffs[c] = make([][]int32, n)
			vd.blockBounds[c] = make([]uint16, n)
		}
	})
}

// decodeVarDCTLFGroupCtx 在上下文取消控制下解码单个VarDCT低频组的直流系数、关联Modular通道及高频块元数据
// 入参: ctx 用于取消控制的上下文, br 低频组位流读取器, vd VarDCT帧数据结构, gmod 全局Modular图像, globalTree 全局Modular决策树, fh 当前帧头, lfGroupIdx 当前低频组索引, numLFGroups 低频组总数
// 返回: error 取消、解码或布局校验错误
func decodeVarDCTLFGroupCtx(ctx context.Context, br *bitReader, vd *vardctFrameData, gmod *modularImage, globalTree *maTree, fh *frameHeader, lfGroupIdx, numLFGroups int) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	codedW, codedH := fh.codedSize()
	lfgd := fh.groupDim() * 8
	lfx := (codedW + lfgd - 1) / lfgd
	gx := lfGroupIdx % lfx
	gy := lfGroupIdx / lfx
	x0 := gx * lfgd
	y0 := gy * lfgd
	lfw := min(lfgd, codedW-x0)
	lfh := min(lfgd, codedH-y0)
	bx0 := x0 / 8
	by0 := y0 / 8
	maxHS := max(vd.chanHShift[0], max(vd.chanHShift[1], vd.chanHShift[2]))
	maxVS := max(vd.chanVShift[0], max(vd.chanVShift[1], vd.chanVShift[2]))
	lfbw := (lfw + 7) / 8
	lfbh := (lfh + 7) / 8
	if vd.anySub {
		lfbw = ((lfbw + (1 << maxHS) - 1) >> maxHS) << maxHS
		lfbh = ((lfbh + (1 << maxVS) - 1) >> maxVS) << maxVS
	}
	modBitDepth := 8
	if gmod.bitDepth > 0 {
		modBitDepth = gmod.bitDepth
	}
	if fh.flags&FlagUseLFFrame == 0 {
		epVal, err := br.readBits(2)
		if err != nil {
			return err
		}
		extraPrec := uint(epVal)
		vd.slabMu.Lock()
		if uint8(extraPrec) > vd.lfExtraPrec {
			vd.lfExtraPrec = uint8(extraPrec)
		}
		vd.slabMu.Unlock()
		modOrder := [3]int{1, 0, 2}
		chans := make([]modularChannel, 3)
		for k := range 3 {
			c := modOrder[k]
			cw := lfbw >> vd.chanHShift[c]
			ch := lfbh >> vd.chanVShift[c]
			chans[k] = modularChannel{w: cw, h: ch}
		}
		mi := &modularImage{channels: chans, wp: defaultWPParams(), bitDepth: modBitDepth, usePool: true}
		defer mi.releasePoolBufs()
		if err := decodeModularSubstreamCtx(ctx, br, mi, globalTree, 1+lfGroupIdx, 0, true); err != nil {
			return err
		}
		if len(mi.channels) < 3 {
			return formatErr("vardct", "LF modular channel count < 3")
		}
		invScale := 65536.0 / (float64(vd.quantizer.globalScale) * float64(vd.quantizer.quantLF) * float64(uint32(1)<<extraPrec))
		mDC := [3]float64{
			float64(vd.lfDequant[0]) * invScale,
			float64(vd.lfDequant[1]) * invScale,
			float64(vd.lfDequant[2]) * invScale,
		}
		for k := range 3 {
			c := modOrder[k]
			src := mi.channels[k].data
			cw := mi.channels[k].w
			ch := mi.channels[k].h
			dstW := vd.lfBlocksW[c]
			dstH := vd.lfBlocksH[c]
			cbx0 := bx0 >> vd.chanHShift[c]
			cby0 := by0 >> vd.chanVShift[c]
			if len(src) < cw*ch || cbx0+cw > dstW || cby0+ch > dstH {
				return formatErr("vardct", "LF modular channel bounds mismatch")
			}
			for y := range ch {
				for x := range cw {
					v := src[y*cw+x]
					di := (cby0+y)*dstW + (cbx0 + x)
					vd.lfQuant[c][di] = v
					vd.lfPlanes[c][di] = float64(v) * mDC[c]
				}
			}
		}
		if !vd.anySub {
			kX := float64(vd.corr.baseCorrX) + float64(int(vd.corr.xFactorLF)-128)/float64(vd.corr.colourFactor)
			kB := float64(vd.corr.baseCorrB) + float64(int(vd.corr.bFactorLF)-128)/float64(vd.corr.colourFactor)
			dstW := vd.lfBlocksW[1]
			for y := range lfbh {
				for x := range lfbw {
					di := (by0+y)*dstW + (bx0 + x)
					yv := vd.lfPlanes[1][di]
					vd.lfPlanes[0][di] += kX * yv
					vd.lfPlanes[2][di] += kB * yv
				}
			}
		}
	}
	if err := decodeModularLFGroupCtx(ctx, br, gmod, globalTree, fh, lfGroupIdx, numLFGroups); err != nil {
		return err
	}
	bwRaw := lfbw
	bhRaw := lfbh
	nbBits := int(ceilLog2(uint32(bwRaw * bhRaw)))
	nbVal, err := br.readBits(nbBits)
	if err != nil {
		return err
	}
	nbBlocks := 1 + int(nbVal)
	if nbBlocks > bwRaw*bhRaw {
		return formatErr("vardct", "HF metadata nb_blocks exceeds LF group block count")
	}
	cw64 := (bwRaw + 7) / 8
	ch64 := (bhRaw + 7) / 8
	hfMeta := &modularImage{
		channels: []modularChannel{
			{w: cw64, h: ch64, hshift: 3, vshift: 3},
			{w: cw64, h: ch64, hshift: 3, vshift: 3},
			{w: nbBlocks, h: 2},
			{w: bwRaw, h: bhRaw},
		},
		wp:       defaultWPParams(),
		bitDepth: modBitDepth,
		usePool:  true,
	}
	defer hfMeta.releasePoolBufs()
	if err := decodeModularSubstreamCtx(ctx, br, hfMeta, globalTree, 1+2*numLFGroups+lfGroupIdx, 0, true); err != nil {
		return err
	}
	if len(hfMeta.channels) < 4 || len(hfMeta.channels[0].data) < cw64*ch64 || len(hfMeta.channels[1].data) < cw64*ch64 || len(hfMeta.channels[2].data) < nbBlocks*2 || len(hfMeta.channels[3].data) < bwRaw*bhRaw {
		return formatErr("vardct", "HF metadata channels truncated")
	}
	cx0 := x0 / 64
	cy0 := y0 / 64
	for y := range ch64 {
		for x := range cw64 {
			if cy0+y >= vd.corrH || cx0+x >= vd.corrW {
				continue
			}
			di := (cy0+y)*vd.corrW + (cx0 + x)
			vd.xFromY[di] = int32(clamp64(int64(hfMeta.channels[0].data[y*cw64+x]), -128, 127))
			vd.bFromY[di] = int32(clamp64(int64(hfMeta.channels[1].data[y*cw64+x]), -128, 127))
		}
	}
	for y := range bhRaw {
		for x := range bwRaw {
			if by0+y >= vd.blocksH || bx0+x >= vd.blocksW {
				continue
			}
			sh := hfMeta.channels[3].data[y*bwRaw+x]
			if sh < 0 || sh > 7 {
				return formatErrf("vardct", "EPF sharpness %d out of range", sh)
			}
			vd.sharpness[(by0+y)*vd.blocksW+(bx0+x)] = sh
		}
	}
	blkInfo := hfMeta.channels[2].data
	covered := make([]bool, bwRaw*bhRaw)
	posY, posX := 0, 0
	gBlocks := fh.groupDim() / 8
	for k := range nbBlocks {
		for posY < bhRaw && covered[posY*bwRaw+posX] {
			posX++
			if posX >= bwRaw {
				posX = 0
				posY++
			}
		}
		if posY >= bhRaw {
			return formatErr("vardct", "HF metadata block count exceeds LF group")
		}
		tVal := blkInfo[k]
		if tVal < 0 || int(tVal) >= numDCTType {
			return formatErrf("vardct", "invalid DctSelect %d", tVal)
		}
		rawMul := blkInfo[nbBlocks+k]
		mul := int32(1 + clamp64(int64(rawMul), 0, 255))
		info := dctTypes[tVal]
		if vd.anySub && (info.coveredX > 1 || info.coveredY > 1) {
			return formatErr("vardct", "multi-block transform forbidden with chroma subsampling")
		}
		if posX+info.coveredX > bwRaw || posY+info.coveredY > bhRaw {
			return formatErr("vardct", "varblock exceeds LF group bounds")
		}
		if posX/gBlocks != (posX+info.coveredX-1)/gBlocks || posY/gBlocks != (posY+info.coveredY-1)/gBlocks {
			return formatErr("vardct", "varblock crosses group boundary")
		}
		for dy := range info.coveredY {
			for dx := range info.coveredX {
				if covered[(posY+dy)*bwRaw+(posX+dx)] {
					return formatErr("vardct", "overlapping varblocks")
				}
				covered[(posY+dy)*bwRaw+(posX+dx)] = true
				gi := (by0+posY+dy)*vd.blocksW + (bx0 + posX + dx)
				vd.blockMeta[gi] = vardctBlockMeta{
					dctType: uint8(tVal),
					hfMul:   mul,
					isStart: dx == 0 && dy == 0,
				}
			}
		}
	}
	for _, cov := range covered {
		if !cov {
			return formatErr("vardct", "HF metadata blocks do not cover LF group")
		}
	}
	return nil
}

// applyAdaptiveLFSmoothing 对VarDCT解码后的低频平面执行自适应平滑滤波以抑制块间条带
// 入参: vd VarDCT帧数据结构, fh 当前帧头
func applyAdaptiveLFSmoothing(vd *vardctFrameData, fh *frameHeader) {
	if fh.flags&(FlagSkipAdaptiveLFSmoothing|FlagUseLFFrame) != 0 {
		return
	}
	invScale := 65536.0 / (float64(vd.quantizer.globalScale) * float64(vd.quantizer.quantLF))
	var invDC [3]float64
	for c := range 3 {
		if vd.lfDequant[c] <= 0 {
			return
		}
		invDC[c] = 1.0 / (float64(vd.lfDequant[c]) * invScale)
	}
	const (
		wCenter = 0.05226273532324128
		wAdj    = 0.20345139757231578
		wDiag   = 0.0334829185968739
	)
	if vd.anySub {
		var out [3][]float64
		for c := range 3 {
			cw, ch := vd.lfBlocksW[c], vd.lfBlocksH[c]
			p := vd.lfPlanes[c]
			if cw < 3 || ch < 3 {
				out[c] = p
				continue
			}
			oc := make([]float64, cw*ch)
			copy(oc, p)
			ic := invDC[c]
			for y := 1; y < ch-1; y++ {
				rowOff := y * cw
				for x := 1; x < cw-1; x++ {
					idx := rowOff + x
					s := p[idx]
					adj := p[idx-1] + p[idx+1] + p[idx-cw] + p[idx+cw]
					diag := p[idx-cw-1] + p[idx-cw+1] + p[idx+cw-1] + p[idx+cw+1]
					wa := wCenter*s + wAdj*adj + wDiag*diag
					gap := max(0.5, math.Abs(wa-s)*ic)
					if f := 3.0 - 4.0*gap; f > 0 {
						oc[idx] = (wa-s)*f + s
					}
				}
			}
			out[c] = oc
		}
		vd.lfPlanes = out
		return
	}
	w, h := vd.lfBlocksW[0], vd.lfBlocksH[0]
	if w < 3 || h < 3 {
		return
	}
	var out [3][]float64
	for c := range 3 {
		out[c] = make([]float64, w*h)
		copy(out[c], vd.lfPlanes[c])
	}
	for y := 1; y < h-1; y++ {
		for x := 1; x < w-1; x++ {
			idx := y*w + x
			var wa, s [3]float64
			gap := 0.5
			for c := range 3 {
				p := vd.lfPlanes[c]
				s[c] = p[idx]
				adj := p[idx-1] + p[idx+1] + p[idx-w] + p[idx+w]
				diag := p[idx-w-1] + p[idx-w+1] + p[idx+w-1] + p[idx+w+1]
				wa[c] = wCenter*s[c] + wAdj*adj + wDiag*diag
				d := math.Abs(wa[c]-s[c]) * invDC[c]
				if d > gap {
					gap = d
				}
			}
			f := 3.0 - 4.0*gap
			if f > 0 {
				for c := range 3 {
					out[c][idx] = (wa[c]-s[c])*f + s[c]
				}
			}
		}
	}
	vd.lfPlanes = out
}

// fillBlockConstF32 将常数值快速填充至目标单精度平面的指定块区域
// 入参: dst 目标单精度平面切片, pw 平面宽度, ph 平面高度, px0 目标块左上横坐标, py0 目标块左上纵坐标, rows 块行数, cols 块列数, val 填充常量值
func fillBlockConstF32(dst []float32, pw, ph, px0, py0, rows, cols int, val float32) {
	if px0 >= 0 && px0+cols <= pw && py0 >= 0 && py0+rows <= ph {
		if rows == 8 && cols == 8 {
			for dy := range 8 {
				r := dst[(py0+dy)*pw+px0:]
				_ = r[7]
				r[0], r[1], r[2], r[3] = val, val, val, val
				r[4], r[5], r[6], r[7] = val, val, val, val
			}
			return
		}
		for dy := range rows {
			r := dst[(py0+dy)*pw+px0 : (py0+dy)*pw+px0+cols]
			for dx := range cols {
				r[dx] = val
			}
		}
		return
	}
	yStart := max(0, -py0)
	yEnd := min(rows, ph-py0)
	xStart := max(0, -px0)
	xEnd := min(cols, pw-px0)
	for dy := yStart; dy < yEnd; dy++ {
		r := dst[(py0+dy)*pw:]
		for dx := xStart; dx < xEnd; dx++ {
			r[px0+dx] = val
		}
	}
}

// copyBlockF32 将单精度空间样本块拷贝写入目标单精度平面的指定块区域
// 入参: dst 目标单精度平面切片, pw 平面宽度, ph 平面高度, px0 目标块左上横坐标, py0 目标块左上纵坐标, rows 块行数, cols 块列数, src 行主序源样本块切片
func copyBlockF32(dst []float32, pw, ph, px0, py0, rows, cols int, src []float32) {
	if px0 >= 0 && px0+cols <= pw && py0 >= 0 && py0+rows <= ph {
		if cols == 8 && rows == 8 {
			for dy := range 8 {
				dRow := dst[(py0+dy)*pw+px0:]
				sRow := src[dy*8:]
				_ = dRow[7]
				_ = sRow[7]
				dRow[0], dRow[1], dRow[2], dRow[3] = sRow[0], sRow[1], sRow[2], sRow[3]
				dRow[4], dRow[5], dRow[6], dRow[7] = sRow[4], sRow[5], sRow[6], sRow[7]
			}
			return
		}
		for dy := range rows {
			dOff := (py0+dy)*pw + px0
			sOff := dy * cols
			copy(dst[dOff:dOff+cols], src[sOff:sOff+cols])
		}
		return
	}
	yStart := max(0, -py0)
	yEnd := min(rows, ph-py0)
	xStart := max(0, -px0)
	xEnd := min(cols, pw-px0)
	if xStart >= xEnd {
		return
	}
	copyW := xEnd - xStart
	for dy := yStart; dy < yEnd; dy++ {
		dOff := (py0+dy)*pw + px0 + xStart
		sOff := dy*cols + xStart
		copy(dst[dOff:dOff+copyW], src[sOff:sOff+copyW])
	}
}

// buildVarDCTBiasLUT 预计算|qv|<=64范围内的三通道反量化偏置查表以消除循环内浮点除法
// 入参: oim Opsin逆矩阵与量化偏置参数
// 返回: [3][129]float32 单精度偏置查表, [3][129]float64 双精度偏置查表
func buildVarDCTBiasLUT(oim OpsinInverseMatrix) ([3][129]float32, [3][129]float64) {
	var lut32 [3][129]float32
	var lut64 [3][129]float64
	qbn := float64(oim.QuantBiasNumerator)
	for c := range 3 {
		qb := float64(oim.QuantBias[c])
		for qv := -64; qv <= 64; qv++ {
			var qf float64
			if qv == 0 {
				qf = 0
			} else if qv == 1 || qv == -1 {
				qf = float64(qv) * qb
			} else {
				qf = float64(qv) - qbn/float64(qv)
			}
			lut64[c][qv+64] = qf
			lut32[c][qv+64] = float32(qf)
		}
	}
	return lut32, lut64
}

// decodeVarDCTPassGroup 解码单个VarDCT高频分组在指定Pass中的非零系数计数、交流系数残差与非零包围盒
// 入参: br 分组位流读取器, vd VarDCT帧数据结构, fh 当前帧头, passIdx 当前Pass索引, groupIdx 当前分组索引
// 返回: error 熵解码或系数校验错误
func decodeVarDCTPassGroup(br *bitReader, vd *vardctFrameData, fh *frameHeader, passIdx, groupIdx int) error {
	vd.ensureBlockCoeffs()
	codedW, codedH := fh.codedSize()
	gd := fh.groupDim()
	gxCount := (codedW + gd - 1) / gd
	gx := groupIdx % gxCount
	gy := groupIdx / gxCount
	x0 := gx * gd
	y0 := gy * gd
	gw := min(gd, codedW-x0)
	gh := min(gd, codedH-y0)
	bx0 := x0 / 8
	by0 := y0 / 8
	gbw := (gw + 7) / 8
	gbh := (gh + 7) / 8
	maxHS := max(vd.chanHShift[0], max(vd.chanHShift[1], vd.chanHShift[2]))
	maxVS := max(vd.chanVShift[0], max(vd.chanVShift[1], vd.chanVShift[2]))
	if vd.anySub {
		gbw = ((gbw + (1 << maxHS) - 1) >> maxHS) << maxHS
		gbh = ((gbh + (1 << maxVS) - 1) >> maxVS) << maxVS
	}
	hp := &vd.hfPasses[passIdx]
	hfpBits := int(ceilLog2(uint32(vd.numPresets)))
	hfpVal, err := br.readBits(hfpBits)
	if err != nil {
		return err
	}
	hfp := int(hfpVal)
	if hfp >= vd.numPresets {
		return formatErr("vardct", "hf preset index out of range")
	}
	nbBlockCtx := vd.bctx.numBlockCtx
	offset := 495 * nbBlockCtx * hfp
	ed := hp.ed.cloneForStream(0)
	defer ed.releaseWindow()
	var fr entropyFastReader
	if err := fr.initWithHint(ed, br, 3*gbw*gbh*64); err != nil {
		return err
	}
	mode := 0
	if ed.usePrefix {
		mode |= 2
	}
	if ed.lz77.enabled {
		mode |= 1
	}
	var shift uint
	if passIdx < len(fh.passes.Shift) {
		shift = uint(fh.passes.Shift[passIdx])
	}
	useLF := fh.flags&FlagUseLFFrame != 0
	nzWork := getVarDCTNZGrid()
	defer putVarDCTNZGrid(nzWork)
	var nzGrid [3][]int
	var nzW [3]int
	for c := range 3 {
		nw := (gbw + (1 << vd.chanHShift[c]) - 1) >> vd.chanHShift[c]
		nh := (gbh + (1 << vd.chanVShift[c]) - 1) >> vd.chanVShift[c]
		nzW[c] = nw
		need := nw * nh
		if cap(nzWork.grid[c]) < need {
			nzWork.grid[c] = make([]int, need)
		}
		g := nzWork.grid[c][:need]
		clear(g)
		nzGrid[c] = g
	}
	chanOrder := [3]int{1, 0, 2}
	slabChunk := min(max(gbw*gbh*64, 4096), vardctMaxSlabCap)
	var localSlabs []*int32Buf
	defer func() {
		if len(localSlabs) > 0 {
			vd.slabMu.Lock()
			vd.coeffSlabs = append(vd.coeffSlabs, localSlabs...)
			vd.slabMu.Unlock()
		}
	}()
	var coeffSlab []int32
	coeffPos := 0
	for by := range gbh {
		for bx := range gbw {
			meta := vd.blockMeta[(by0+by)*vd.blocksW+(bx0+bx)]
			if !meta.isStart {
				continue
			}
			info := dctTypes[meta.dctType]
			numBlocks := info.coveredX * info.coveredY
			blkShift := uint(bits.TrailingZeros(uint(numBlocks)))
			blkMask := numBlocks - 1
			size := numBlocks * 64
			colShift := uint(bits.TrailingZeros(uint(info.coeffCols)))
			colMask := info.coeffCols - 1
			for _, c := range chanOrder {
				hs := vd.chanHShift[c]
				vs := vd.chanVShift[c]
				if (bx&((1<<hs)-1)) != 0 || (by&((1<<vs)-1)) != 0 {
					continue
				}
				cbx := bx >> hs
				cby := by >> vs
				gcx := (bx0 + bx) >> hs
				gcy := (by0 + by) >> vs
				var qdc [3]int32
				if !useLF {
					for cc := range 3 {
						qcx := min((bx0+bx)>>vd.chanHShift[cc], vd.lfBlocksW[cc]-1)
						qcy := min((by0+by)>>vd.chanVShift[cc], vd.lfBlocksH[cc]-1)
						qdc[cc] = vd.lfQuant[cc][qcy*vd.lfBlocksW[cc]+qcx]
					}
				}
				qfMul := meta.hfMul
				bCtx := vd.bctx.blockContext(c, info.orderID, qfMul, qdc, useLF)
				nw := nzW[c]
				var predNZ int
				if cbx == 0 && cby == 0 {
					predNZ = 32
				} else if cbx == 0 {
					predNZ = nzGrid[c][(cby-1)*nw+cbx]
				} else if cby == 0 {
					predNZ = nzGrid[c][cby*nw+cbx-1]
				} else {
					predNZ = (nzGrid[c][(cby-1)*nw+cbx] + nzGrid[c][cby*nw+cbx-1] + 1) >> 1
				}
				var nzCtx int
				if predNZ < 8 {
					nzCtx = bCtx + nbBlockCtx*predNZ
				} else {
					nzCtx = bCtx + nbBlockCtx*(4+predNZ/2)
				}
				var nzU uint32
				switch mode {
				case 0:
					nzU, err = fr.readUintANSNoLZ(nzCtx + offset)
				case 1:
					nzU, err = fr.readUintANSLZ(nzCtx + offset)
				case 2:
					nzU, err = fr.readUintPrefixNoLZ(nzCtx + offset)
				default:
					nzU, err = fr.readUintPrefixLZ(nzCtx + offset)
				}
				if err != nil {
					return err
				}
				nz := int(nzU)
				if nz > size-numBlocks {
					return formatErr("vardct", "non_zeros exceeds block size")
				}
				if numBlocks == 1 {
					nzGrid[c][cby*nw+cbx] = nz
				} else {
					avgNZ := (nz + blkMask) >> blkShift
					for dy := range info.coveredY {
						for dx := range info.coveredX {
							nzGrid[c][(cby+dy)*nw+(cbx+dx)] = avgNZ
						}
					}
				}
				if nz == 0 {
					continue
				}
				order := hp.orders[info.orderID][c]
				if order == nil {
					order = naturalCoeffOrder(info.orderID)
				}
				baseCtx := bCtx*458 + 37*nbBlockCtx + offset
				blkIdx := gcy*vd.lfBlocksW[c] + gcx
				qArr := vd.blockCoeffs[c][blkIdx]
				maxX, maxY := 0, 0
				if qArr == nil {
					if coeffPos+size > len(coeffSlab) {
						need := max(slabChunk, size)
						sb := getVarDCTInt32Slab(need)
						localSlabs = append(localSlabs, sb)
						coeffSlab = sb.data
						coeffPos = 0
					}
					qArr = coeffSlab[coeffPos : coeffPos+size : coeffPos+size]
					coeffPos += size
					vd.blockCoeffs[c][blkIdx] = qArr
				} else {
					prevB := vd.blockBounds[c][blkIdx]
					maxX = int(prevB & 0xff)
					maxY = int(prevB >> 8)
				}
				remNZ := nz
				prev := 1
				if remNZ > size/16 {
					prev = 0
				}
				if numBlocks == 1 && mode == 0 {
					_ = order[63]
					_ = qArr[63]
					state := fr.state
					buf := fr.buf
					nbits := fr.bits
					data := fr.data
					bytePos := fr.bytePos
					dataLimit := len(data) - 4
					if fr.overrun != 0 {
						dataLimit = -1
					}
					clusters := fr.clusters
					configs := fr.configs
					ansTable := fr.ansTable
					for k := 1; k < 64 && remNZ > 0; k++ {
						if remNZ > 64-k {
							fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
							return formatErr("vardct", "remaining non_zeros exceeds remaining coefficients")
						}
						cCtx := (coeffNumNonzeroContext[remNZ]+coeffFreqContext[k])*2 + prev + baseCtx
						cl := clusters[cCtx]
						e := ansTable[(uint32(cl)<<ansLogTabSize)|(state&ansTabMask)]
						tok := e & 0xff
						state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
						if state < (1 << 16) {
							if nbits < 16 {
								if bytePos <= dataLimit {
									buf |= uint64(binary.LittleEndian.Uint32(data[bytePos:])) << uint(nbits)
									bytePos += 4
									nbits += 32
								} else {
									fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
									fr.refill()
									bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
									if nbits < 16 {
										fr.state = state
										return fr.failEOF(16)
									}
								}
							}
							state = (state << 16) | uint32(buf&0xffff)
							buf >>= 16
							nbits -= 16
						}
						cfg := configs[cl]
						var u uint32
						if tok < cfg.split {
							u = tok
						} else {
							fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
							var uerr error
							u, uerr = fr.readHybridFast(cfg, tok)
							if uerr != nil {
								return uerr
							}
							bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
						}
						if u != 0 {
							val64 := int64(unpackSigned(u)) << shift
							pos := int(order[k])
							sum64 := int64(qArr[pos]) + val64
							if sum64 < math.MinInt32 || sum64 > math.MaxInt32 {
								fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
								return formatErr("vardct", "AC coefficient overflow")
							}
							qArr[pos] = int32(sum64)
							if px := pos & 7; px > maxX {
								maxX = px
							}
							if py := pos >> 3; py > maxY {
								maxY = py
							}
							remNZ--
							prev = 1
						} else {
							prev = 0
						}
					}
					fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
				} else if numBlocks == 1 && mode == 2 {
					_ = order[63]
					_ = qArr[63]
					for k := 1; k < 64 && remNZ > 0; k++ {
						if remNZ > 64-k {
							return formatErr("vardct", "remaining non_zeros exceeds remaining coefficients")
						}
						cCtx := (coeffNumNonzeroContext[remNZ]+coeffFreqContext[k])*2 + prev + baseCtx
						u, uerr := fr.readUintPrefixNoLZ(cCtx)
						if uerr != nil {
							return uerr
						}
						if u != 0 {
							val64 := int64(unpackSigned(u)) << shift
							pos := int(order[k])
							sum64 := int64(qArr[pos]) + val64
							if sum64 < math.MinInt32 || sum64 > math.MaxInt32 {
								return formatErr("vardct", "AC coefficient overflow")
							}
							qArr[pos] = int32(sum64)
							if px := pos & 7; px > maxX {
								maxX = px
							}
							if py := pos >> 3; py > maxY {
								maxY = py
							}
							remNZ--
							prev = 1
						} else {
							prev = 0
						}
					}
				} else if numBlocks > 1 && mode == 0 {
					_ = order[size-1]
					_ = qArr[size-1]
					state := fr.state
					buf := fr.buf
					nbits := fr.bits
					data := fr.data
					bytePos := fr.bytePos
					dataLimit := len(data) - 4
					if fr.overrun != 0 {
						dataLimit = -1
					}
					clusters := fr.clusters
					configs := fr.configs
					ansTable := fr.ansTable
					for k := numBlocks; k < size && remNZ > 0; k++ {
						if remNZ > size-k {
							fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
							return formatErr("vardct", "remaining non_zeros exceeds remaining coefficients")
						}
						nzIdx := (remNZ + blkMask) >> blkShift
						kIdx := k >> blkShift
						cCtx := (coeffNumNonzeroContext[nzIdx]+coeffFreqContext[kIdx])*2 + prev + baseCtx
						cl := clusters[cCtx]
						e := ansTable[(uint32(cl)<<ansLogTabSize)|(state&ansTabMask)]
						tok := e & 0xff
						state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
						if state < (1 << 16) {
							if nbits < 16 {
								if bytePos <= dataLimit {
									buf |= uint64(binary.LittleEndian.Uint32(data[bytePos:])) << uint(nbits)
									bytePos += 4
									nbits += 32
								} else {
									fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
									fr.refill()
									bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
									if nbits < 16 {
										fr.state = state
										return fr.failEOF(16)
									}
								}
							}
							state = (state << 16) | uint32(buf&0xffff)
							buf >>= 16
							nbits -= 16
						}
						cfg := configs[cl]
						var u uint32
						if tok < cfg.split {
							u = tok
						} else {
							fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
							var uerr error
							u, uerr = fr.readHybridFast(cfg, tok)
							if uerr != nil {
								return uerr
							}
							bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
						}
						if u != 0 {
							val64 := int64(unpackSigned(u)) << shift
							pos := int(order[k])
							sum64 := int64(qArr[pos]) + val64
							if sum64 < math.MinInt32 || sum64 > math.MaxInt32 {
								fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
								return formatErr("vardct", "AC coefficient overflow")
							}
							qArr[pos] = int32(sum64)
							if px := pos & colMask; px > maxX {
								maxX = px
							}
							if py := pos >> colShift; py > maxY {
								maxY = py
							}
							remNZ--
							prev = 1
						} else {
							prev = 0
						}
					}
					fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
				} else {
					for k := numBlocks; k < size && remNZ > 0; k++ {
						if remNZ > size-k {
							return formatErr("vardct", "remaining non_zeros exceeds remaining coefficients")
						}
						if (mode&1) != 0 && fr.lzNumToCopy > 1 {
							if maxZero := size - k - remNZ; maxZero > 0 {
								if skipped := fr.skipLZ77Zeros(maxZero); skipped > 0 {
									k += skipped - 1
									prev = 0
									continue
								}
							}
						}
						nzIdx := (remNZ + blkMask) >> blkShift
						kIdx := k >> blkShift
						cCtx := (coeffNumNonzeroContext[nzIdx]+coeffFreqContext[kIdx])*2 + prev + baseCtx
						var u uint32
						var uerr error
						switch mode {
						case 0:
							u, uerr = fr.readUintANSNoLZ(cCtx)
						case 1:
							u, uerr = fr.readUintANSLZ(cCtx)
						case 2:
							u, uerr = fr.readUintPrefixNoLZ(cCtx)
						default:
							u, uerr = fr.readUintPrefixLZ(cCtx)
						}
						if uerr != nil {
							return uerr
						}
						if u != 0 {
							val64 := int64(unpackSigned(u)) << shift
							pos := int(order[k])
							sum64 := int64(qArr[pos]) + val64
							if sum64 < math.MinInt32 || sum64 > math.MaxInt32 {
								return formatErr("vardct", "AC coefficient overflow")
							}
							qArr[pos] = int32(sum64)
							if px := pos & colMask; px > maxX {
								maxX = px
							}
							if py := pos >> colShift; py > maxY {
								maxY = py
							}
							remNZ--
							prev = 1
						} else {
							prev = 0
						}
					}
				}
				if remNZ != 0 {
					return formatErr("vardct", "non_zeros did not reach zero")
				}
				vd.blockBounds[c][blkIdx] = uint16((maxY << 8) | maxX)
			}
		}
	}
	fr.sync()
	return ed.finish(br)
}

// initVarDCTFusedReconCtx 分配单Pass融合重建的输出平面并预计算帧级反量化与偏置查找表参数
// 入参: vd VarDCT帧数据结构, fh 当前帧头, hdr 码流头, roi 可选编码坐标系局部重建矩形, pooled 各通道是否使用分桶池化缓冲, needClear 为真时对池化平面清零
// 返回: *vardctFusedReconCtx 融合重建共享上下文指针, [3]*float32Buf 对应的池化缓冲句柄
func initVarDCTFusedReconCtx(vd *vardctFrameData, fh *frameHeader, hdr *codestreamHeader, roi *image.Rectangle, pooled [3]bool, needClear bool) (*vardctFusedReconCtx, [3]*float32Buf) {
	codedW, codedH := fh.codedSize()
	useLocal := roi != nil && !roi.Empty()
	rc := &vardctFusedReconCtx{
		useLocal:        useLocal,
		roiW:            codedW,
		roiH:            codedH,
		invGS:           65536.0 / float64(vd.quantizer.globalScale),
		qmScale:         [3]float64{1.0, 1.0, 1.0},
		qbnF32:          float32(hdr.opsinMatrix.QuantBiasNumerator),
		invColourFactor: 1.0 / float64(vd.corr.colourFactor),
	}
	if hdr.xybEncoded {
		rc.qmScale[0] = math.Pow(0.8, float64(int(fh.xQMScale)-2))
		rc.qmScale[2] = math.Pow(0.8, float64(int(fh.bQMScale)-2))
	}
	rc.biasLUT32, _ = buildVarDCTBiasLUT(hdr.opsinMatrix)
	var poolBufs [3]*float32Buf
	if useLocal {
		rc.ox, rc.oy = roi.Min.X, roi.Min.Y
		rc.roiW, rc.roiH = roi.Dx(), roi.Dy()
		for c := range 3 {
			chHS := vd.chanHShift[c]
			chVS := vd.chanVShift[c]
			rc.oxCh[c] = rc.ox >> chHS
			rc.oyCh[c] = rc.oy >> chVS
			rc.ws[c] = (rc.roiW + (1 << chHS) - 1) >> chHS
			rc.hs[c] = (rc.roiH + (1 << chVS) - 1) >> chVS
			n := rc.ws[c] * rc.hs[c]
			if pooled[c] {
				b := getFilterBuf(n)
				if needClear {
					clear(b.data)
				}
				rc.planes[c] = b.data
				poolBufs[c] = b
			} else {
				rc.planes[c] = make([]float32, n)
			}
		}
		return rc, poolBufs
	}
	for c := range 3 {
		cw := (codedW + (1 << vd.chanHShift[c]) - 1) >> vd.chanHShift[c]
		ch := (codedH + (1 << vd.chanVShift[c]) - 1) >> vd.chanVShift[c]
		rc.ws[c] = cw
		rc.hs[c] = ch
		n := cw * ch
		if pooled[c] {
			b := getFilterBuf(n)
			if needClear {
				clear(b.data)
			}
			rc.planes[c] = b.data
			poolBufs[c] = b
		} else {
			rc.planes[c] = make([]float32, n)
		}
	}
	return rc, poolBufs
}

// decodeAndReconstructVarDCTGroupFused 对单个单Pass VarDCT分组执行块级单趟融合解码，在L1局部缓冲内直通完成AC熵解码、反量化、CfL、IDCT与平面写出
// 入参: br 分组位流读取器, vd VarDCT帧数据结构, fh 当前帧头, hdr 码流头, groupIdx 当前分组索引, rc 融合重建共享上下文指针
// 返回: error 熵解码或系数校验错误
func decodeAndReconstructVarDCTGroupFused(br *bitReader, vd *vardctFrameData, fh *frameHeader, hdr *codestreamHeader, groupIdx int, rc *vardctFusedReconCtx) error {
	codedW, codedH := fh.codedSize()
	gd := fh.groupDim()
	gxCount := (codedW + gd - 1) / gd
	gx := groupIdx % gxCount
	gy := groupIdx / gxCount
	x0 := gx * gd
	y0 := gy * gd
	gw := min(gd, codedW-x0)
	gh := min(gd, codedH-y0)
	bx0 := x0 / 8
	by0 := y0 / 8
	gbw := (gw + 7) / 8
	gbh := (gh + 7) / 8
	maxHS := max(vd.chanHShift[0], max(vd.chanHShift[1], vd.chanHShift[2]))
	maxVS := max(vd.chanVShift[0], max(vd.chanVShift[1], vd.chanVShift[2]))
	if vd.anySub {
		gbw = ((gbw + (1 << maxHS) - 1) >> maxHS) << maxHS
		gbh = ((gbh + (1 << maxVS) - 1) >> maxVS) << maxVS
	}
	hp := &vd.hfPasses[0]
	hfpBits := int(ceilLog2(uint32(vd.numPresets)))
	hfpVal, err := br.readBits(hfpBits)
	if err != nil {
		return err
	}
	hfp := int(hfpVal)
	if hfp >= vd.numPresets {
		return formatErr("vardct", "hf preset index out of range")
	}
	nbBlockCtx := vd.bctx.numBlockCtx
	offset := 495 * nbBlockCtx * hfp
	ed := hp.ed.cloneForStream(0)
	defer ed.releaseWindow()
	var fr entropyFastReader
	if err := fr.initWithHint(ed, br, 3*gbw*gbh*64); err != nil {
		return err
	}
	mode := 0
	if ed.usePrefix {
		mode |= 2
	}
	if ed.lz77.enabled {
		mode |= 1
	}
	var shift uint
	if len(fh.passes.Shift) > 0 {
		shift = uint(fh.passes.Shift[0])
	}
	useLF := fh.flags&FlagUseLFFrame != 0
	nzWork := getVarDCTNZGrid()
	defer putVarDCTNZGrid(nzWork)
	var nzGrid [3][]int
	var nzW [3]int
	for c := range 3 {
		nw := (gbw + (1 << vd.chanHShift[c]) - 1) >> vd.chanHShift[c]
		nh := (gbh + (1 << vd.chanVShift[c]) - 1) >> vd.chanVShift[c]
		nzW[c] = nw
		need := nw * nh
		if cap(nzWork.grid[c]) < need {
			nzWork.grid[c] = make([]int, need)
		}
		g := nzWork.grid[c][:need]
		clear(g)
		nzGrid[c] = g
	}
	work := getVarDCTWork()
	defer putVarDCTWork(work)
	var dqCache32 [17][3][]float32
	dq8x8 := [3][]float32{
		vd.dequant.matrixF32(0, 0),
		vd.dequant.matrixF32(0, 1),
		vd.dequant.matrixF32(0, 2),
	}
	dqCache32[0] = dq8x8
	var dc8 [3][64]float32
	var samp8 [64]float32
	chanOrder := [3]int{1, 0, 2}
	rf := fh.restoration
	useLocal := rc.useLocal
	ox, oy, roiW, roiH := rc.ox, rc.oy, rc.roiW, rc.roiH
	invGS := rc.invGS
	qbnF32 := rc.qbnF32
	invColourFactor := rc.invColourFactor
	for by := range gbh {
		for bx := range gbw {
			gbx := bx0 + bx
			gby := by0 + by
			gi := gby*vd.blocksW + gbx
			meta := vd.blockMeta[gi]
			hfMul := meta.hfMul
			if hfMul <= 0 {
				hfMul = 1
			}
			if rf.EPFIters > 0 {
				mulVal := invGS / float64(hfMul)
				vd.sigmaMap[gi] = float32(mulVal * float64(rf.EPFQuantMul) * float64(rf.EPFSharpLUT[vd.sharpness[gi]]))
			}
			if !meta.isStart {
				continue
			}
			dt := int(meta.dctType)
			info := dctTypes[dt]
			numBlocks := info.coveredX * info.coveredY
			blkShift := uint(bits.TrailingZeros(uint(numBlocks)))
			blkMask := numBlocks - 1
			size := numBlocks * 64
			colShift := uint(bits.TrailingZeros(uint(info.coeffCols)))
			colMask := info.coeffCols - 1
			inROI := true
			if useLocal {
				if !vd.anySub {
					if gbx*8+info.cols <= ox || gbx*8 >= ox+roiW || gby*8+info.rows <= oy || gby*8 >= oy+roiH {
						inROI = false
					}
				} else {
					spanX := info.cols << maxHS
					spanY := info.rows << maxVS
					if gbx*8+spanX <= ox || gbx*8 >= ox+roiW || gby*8+spanY <= oy || gby*8 >= oy+roiH {
						inROI = false
					}
				}
			}
			isSmall := !info.isLargeDCT || dt == dct8x8
			mulBase := invGS / float64(hfMul)
			var active [3]bool
			var hasAC [3]bool
			var dCoeffs32 [3][]float32
			yLastPos := 0
			yMaxX, yMaxY := 0, 0
			for _, c := range chanOrder {
				hs := vd.chanHShift[c]
				vs := vd.chanVShift[c]
				if (bx&((1<<hs)-1)) != 0 || (by&((1<<vs)-1)) != 0 {
					continue
				}
				active[c] = true
				cbx := bx >> hs
				cby := by >> vs
				var qdc [3]int32
				if !useLF {
					for cc := range 3 {
						qcx := min(gbx>>vd.chanHShift[cc], vd.lfBlocksW[cc]-1)
						qcy := min(gby>>vd.chanVShift[cc], vd.lfBlocksH[cc]-1)
						qdc[cc] = vd.lfQuant[cc][qcy*vd.lfBlocksW[cc]+qcx]
					}
				}
				bCtx := vd.bctx.blockContext(c, info.orderID, meta.hfMul, qdc, useLF)
				nw := nzW[c]
				var predNZ int
				if cbx == 0 && cby == 0 {
					predNZ = 32
				} else if cbx == 0 {
					predNZ = nzGrid[c][(cby-1)*nw+cbx]
				} else if cby == 0 {
					predNZ = nzGrid[c][cby*nw+cbx-1]
				} else {
					predNZ = (nzGrid[c][(cby-1)*nw+cbx] + nzGrid[c][cby*nw+cbx-1] + 1) >> 1
				}
				var nzCtx int
				if predNZ < 8 {
					nzCtx = bCtx + nbBlockCtx*predNZ
				} else {
					nzCtx = bCtx + nbBlockCtx*(4+predNZ/2)
				}
				var nzU uint32
				switch mode {
				case 0:
					nzU, err = fr.readUintANSNoLZ(nzCtx + offset)
				case 1:
					nzU, err = fr.readUintANSLZ(nzCtx + offset)
				case 2:
					nzU, err = fr.readUintPrefixNoLZ(nzCtx + offset)
				default:
					nzU, err = fr.readUintPrefixLZ(nzCtx + offset)
				}
				if err != nil {
					return err
				}
				nz := int(nzU)
				if nz > size-numBlocks {
					return formatErr("vardct", "non_zeros exceeds block size")
				}
				if numBlocks == 1 {
					nzGrid[c][cby*nw+cbx] = nz
				} else {
					avgNZ := (nz + blkMask) >> blkShift
					for dy := range info.coveredY {
						for dx := range info.coveredX {
							nzGrid[c][(cby+dy)*nw+(cbx+dx)] = avgNZ
						}
					}
				}
				if nz == 0 {
					continue
				}
				order := hp.orders[info.orderID][c]
				if order == nil {
					order = naturalCoeffOrder(info.orderID)
				}
				baseCtx := bCtx*458 + 37*nbBlockCtx + offset
				var dc []float32
				var dqMat []float32
				var mulC float32
				lut := &rc.biasLUT32[c]
				if inROI {
					hasAC[c] = true
					if isSmall {
						dc8[c] = [64]float32{}
						dc = dc8[c][:]
					} else {
						if cap(work.dcBuf32[c]) < size {
							work.dcBuf32[c] = make([]float32, size)
						}
						dc = work.dcBuf32[c][:size]
						clear(dc)
						dCoeffs32[c] = dc
					}
					if dt == dct8x8 {
						dqMat = dq8x8[c]
					} else {
						dqMat = dqCache32[info.quantIdx][c]
						if dqMat == nil {
							dqMat = vd.dequant.matrixF32(info.quantIdx, c)
							dqCache32[info.quantIdx][c] = dqMat
						}
					}
					mulC = float32(mulBase * rc.qmScale[c])
				}
				remNZ := nz
				prev := 1
				if remNZ > size/16 {
					prev = 0
				}
				if numBlocks == 1 && mode == 0 {
					_ = order[63]
					state := fr.state
					buf := fr.buf
					nbits := fr.bits
					data := fr.data
					bytePos := fr.bytePos
					dataLimit := len(data) - 4
					if fr.overrun != 0 {
						dataLimit = -1
					}
					clusters := fr.clusters
					configs := fr.configs
					ansTable := fr.ansTable
					if inROI {
						_ = dc[63]
						_ = dqMat[63]
						for k := 1; k < 64 && remNZ > 0; k++ {
							if remNZ > 64-k {
								fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
								return formatErr("vardct", "remaining non_zeros exceeds remaining coefficients")
							}
							cCtx := (coeffNumNonzeroContext[remNZ]+coeffFreqContext[k])*2 + prev + baseCtx
							cl := clusters[cCtx]
							e := ansTable[(uint32(cl)<<ansLogTabSize)|(state&ansTabMask)]
							tok := e & 0xff
							state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
							if state < (1 << 16) {
								if nbits < 16 {
									if bytePos <= dataLimit {
										buf |= uint64(binary.LittleEndian.Uint32(data[bytePos:])) << uint(nbits)
										bytePos += 4
										nbits += 32
									} else {
										fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
										fr.refill()
										bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
										if nbits < 16 {
											fr.state = state
											return fr.failEOF(16)
										}
									}
								}
								state = (state << 16) | uint32(buf&0xffff)
								buf >>= 16
								nbits -= 16
							}
							cfg := configs[cl]
							var u uint32
							if tok < cfg.split {
								u = tok
							} else {
								fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
								var uerr error
								u, uerr = fr.readHybridFast(cfg, tok)
								if uerr != nil {
									return uerr
								}
								bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
							}
							if u != 0 {
								var qv int32
								if shift == 0 {
									qv = unpackSigned(u)
								} else {
									val64 := int64(unpackSigned(u)) << shift
									if val64 < math.MinInt32 || val64 > math.MaxInt32 {
										fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
										return formatErr("vardct", "AC coefficient overflow")
									}
									qv = int32(val64)
								}
								pos := int(order[k])
								var qf float32
								if uint32(qv+64) <= 128 {
									qf = lut[qv+64]
								} else {
									f := float32(qv)
									qf = f - qbnF32/f
								}
								dc[pos] = qf * mulC * dqMat[pos]
								if c == 1 && pos > yLastPos {
									yLastPos = pos
								}
								remNZ--
								prev = 1
							} else {
								prev = 0
							}
						}
					} else {
						for k := 1; k < 64 && remNZ > 0; k++ {
							if remNZ > 64-k {
								fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
								return formatErr("vardct", "remaining non_zeros exceeds remaining coefficients")
							}
							cCtx := (coeffNumNonzeroContext[remNZ]+coeffFreqContext[k])*2 + prev + baseCtx
							cl := clusters[cCtx]
							e := ansTable[(uint32(cl)<<ansLogTabSize)|(state&ansTabMask)]
							tok := e & 0xff
							state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
							if state < (1 << 16) {
								if nbits < 16 {
									if bytePos <= dataLimit {
										buf |= uint64(binary.LittleEndian.Uint32(data[bytePos:])) << uint(nbits)
										bytePos += 4
										nbits += 32
									} else {
										fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
										fr.refill()
										bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
										if nbits < 16 {
											fr.state = state
											return fr.failEOF(16)
										}
									}
								}
								state = (state << 16) | uint32(buf&0xffff)
								buf >>= 16
								nbits -= 16
							}
							cfg := configs[cl]
							var u uint32
							if tok < cfg.split {
								u = tok
							} else {
								fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
								var uerr error
								u, uerr = fr.readHybridFast(cfg, tok)
								if uerr != nil {
									return uerr
								}
								bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
							}
							if u != 0 {
								if shift != 0 {
									val64 := int64(unpackSigned(u)) << shift
									if val64 < math.MinInt32 || val64 > math.MaxInt32 {
										fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
										return formatErr("vardct", "AC coefficient overflow")
									}
								}
								remNZ--
								prev = 1
							} else {
								prev = 0
							}
						}
					}
					fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
				} else if numBlocks > 1 && mode == 0 {
					_ = order[size-1]
					state := fr.state
					buf := fr.buf
					nbits := fr.bits
					data := fr.data
					bytePos := fr.bytePos
					dataLimit := len(data) - 4
					if fr.overrun != 0 {
						dataLimit = -1
					}
					clusters := fr.clusters
					configs := fr.configs
					ansTable := fr.ansTable
					if inROI {
						_ = dc[size-1]
						_ = dqMat[size-1]
					}
					for k := numBlocks; k < size && remNZ > 0; k++ {
						if remNZ > size-k {
							fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
							return formatErr("vardct", "remaining non_zeros exceeds remaining coefficients")
						}
						nzIdx := (remNZ + blkMask) >> blkShift
						kIdx := k >> blkShift
						cCtx := (coeffNumNonzeroContext[nzIdx]+coeffFreqContext[kIdx])*2 + prev + baseCtx
						cl := clusters[cCtx]
						e := ansTable[(uint32(cl)<<ansLogTabSize)|(state&ansTabMask)]
						tok := e & 0xff
						state = ((e>>20)+1)*(state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
						if state < (1 << 16) {
							if nbits < 16 {
								if bytePos <= dataLimit {
									buf |= uint64(binary.LittleEndian.Uint32(data[bytePos:])) << uint(nbits)
									bytePos += 4
									nbits += 32
								} else {
									fr.bytePos, fr.buf, fr.bits = bytePos, buf, nbits
									fr.refill()
									bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
									if nbits < 16 {
										fr.state = state
										return fr.failEOF(16)
									}
								}
							}
							state = (state << 16) | uint32(buf&0xffff)
							buf >>= 16
							nbits -= 16
						}
						cfg := configs[cl]
						var u uint32
						if tok < cfg.split {
							u = tok
						} else {
							fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
							var uerr error
							u, uerr = fr.readHybridFast(cfg, tok)
							if uerr != nil {
								return uerr
							}
							bytePos, buf, nbits = fr.bytePos, fr.buf, fr.bits
						}
						if u != 0 {
							var qv int32
							if shift == 0 {
								qv = unpackSigned(u)
							} else {
								val64 := int64(unpackSigned(u)) << shift
								if val64 < math.MinInt32 || val64 > math.MaxInt32 {
									fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
									return formatErr("vardct", "AC coefficient overflow")
								}
								qv = int32(val64)
							}
							if inROI {
								pos := int(order[k])
								var qf float32
								if uint32(qv+64) <= 128 {
									qf = lut[qv+64]
								} else {
									f := float32(qv)
									qf = f - qbnF32/f
								}
								dc[pos] = qf * mulC * dqMat[pos]
								if c == 1 {
									if px := pos & colMask; px > yMaxX {
										yMaxX = px
									}
									if py := pos >> colShift; py > yMaxY {
										yMaxY = py
									}
								}
							}
							remNZ--
							prev = 1
						} else {
							prev = 0
						}
					}
					fr.state, fr.bytePos, fr.buf, fr.bits = state, bytePos, buf, nbits
				} else {
					for k := numBlocks; k < size && remNZ > 0; k++ {
						if remNZ > size-k {
							return formatErr("vardct", "remaining non_zeros exceeds remaining coefficients")
						}
						if (mode&1) != 0 && fr.lzNumToCopy > 1 {
							if maxZero := size - k - remNZ; maxZero > 0 {
								if skipped := fr.skipLZ77Zeros(maxZero); skipped > 0 {
									k += skipped - 1
									prev = 0
									continue
								}
							}
						}
						nzIdx := (remNZ + blkMask) >> blkShift
						kIdx := k >> blkShift
						cCtx := (coeffNumNonzeroContext[nzIdx]+coeffFreqContext[kIdx])*2 + prev + baseCtx
						var u uint32
						var uerr error
						switch mode {
						case 0:
							u, uerr = fr.readUintANSNoLZ(cCtx)
						case 1:
							u, uerr = fr.readUintANSLZ(cCtx)
						case 2:
							u, uerr = fr.readUintPrefixNoLZ(cCtx)
						default:
							u, uerr = fr.readUintPrefixLZ(cCtx)
						}
						if uerr != nil {
							return uerr
						}
						if u != 0 {
							var qv int32
							if shift == 0 {
								qv = unpackSigned(u)
							} else {
								val64 := int64(unpackSigned(u)) << shift
								if val64 < math.MinInt32 || val64 > math.MaxInt32 {
									return formatErr("vardct", "AC coefficient overflow")
								}
								qv = int32(val64)
							}
							if inROI {
								pos := int(order[k])
								var qf float32
								if uint32(qv+64) <= 128 {
									qf = lut[qv+64]
								} else {
									f := float32(qv)
									qf = f - qbnF32/f
								}
								dc[pos] = qf * mulC * dqMat[pos]
								if c == 1 {
									if isSmall {
										if pos > yLastPos {
											yLastPos = pos
										}
									} else {
										if px := pos & colMask; px > yMaxX {
											yMaxX = px
										}
										if py := pos >> colShift; py > yMaxY {
											yMaxY = py
										}
									}
								}
							}
							remNZ--
							prev = 1
						} else {
							prev = 0
						}
					}
				}
				if remNZ != 0 {
					return formatErr("vardct", "non_zeros did not reach zero")
				}
			}
			if !inROI {
				continue
			}
			if isSmall {
				if !vd.anySub && hasAC[1] {
					cIdx := (gby/8)*vd.corrW + (gbx / 8)
					kX := float32(float64(vd.corr.baseCorrX) + float64(vd.xFromY[cIdx])*invColourFactor)
					kB := float32(float64(vd.corr.baseCorrB) + float64(vd.bFromY[cIdx])*invColourFactor)
					cflX := active[0] && kX != 0
					cflB := active[2] && kB != 0
					if cflX && !hasAC[0] {
						dc8[0] = [64]float32{}
						hasAC[0] = true
					}
					if cflB && !hasAC[2] {
						dc8[2] = [64]float32{}
						hasAC[2] = true
					}
					if cflX || cflB {
						dcY := &dc8[1]
						dcX := &dc8[0]
						dcB := &dc8[2]
						for pos := 1; pos <= yLastPos; pos++ {
							if yv := dcY[pos]; yv != 0 {
								if cflX {
									dcX[pos] += kX * yv
								}
								if cflB {
									dcB[pos] += kB * yv
								}
							}
						}
					}
				}
				for c := range 3 {
					if !active[c] {
						continue
					}
					gcx := gbx >> vd.chanHShift[c]
					gcy := gby >> vd.chanVShift[c]
					pw, ph := rc.ws[c], rc.hs[c]
					px0 := gcx*8 - rc.oxCh[c]
					py0 := gcy*8 - rc.oyCh[c]
					dcVal := float32(vd.lfPlanes[c][gcy*vd.lfBlocksW[c]+gcx])
					if !hasAC[c] {
						fillBlockConstF32(rc.planes[c], pw, ph, px0, py0, 8, 8, dcVal)
						continue
					}
					dc8[c][0] = dcVal
					if dt == dct8x8 {
						args := idctColF32Args{src: &dc8[c][0], dst: &samp8[0], c: &idctSIMDConstF32}
						idct2D8x8F32SIMD(&args)
					} else {
						transformSmallBlockF32(dc8[c][:], samp8[:], dt)
					}
					copyBlockF32(rc.planes[c], pw, ph, px0, py0, 8, 8, samp8[:])
				}
				continue
			}
			cx := info.coeffCols / 8
			cy := info.coeffRows / 8
			if !vd.anySub && hasAC[1] && (active[0] || active[2]) {
				cIdx := (gby/8)*vd.corrW + (gbx / 8)
				kX := float32(float64(vd.corr.baseCorrX) + float64(vd.xFromY[cIdx])*invColourFactor)
				kB := float32(float64(vd.corr.baseCorrB) + float64(vd.bFromY[cIdx])*invColourFactor)
				cflX := active[0] && kX != 0
				cflB := active[2] && kB != 0
				if cflX && dCoeffs32[0] == nil {
					if cap(work.dcBuf32[0]) < size {
						work.dcBuf32[0] = make([]float32, size)
					}
					dc0 := work.dcBuf32[0][:size]
					clear(dc0)
					dCoeffs32[0] = dc0
					hasAC[0] = true
				}
				if cflB && dCoeffs32[2] == nil {
					if cap(work.dcBuf32[2]) < size {
						work.dcBuf32[2] = make([]float32, size)
					}
					dc2 := work.dcBuf32[2][:size]
					clear(dc2)
					dCoeffs32[2] = dc2
					hasAC[2] = true
				}
				if cflX || cflB {
					dcY := dCoeffs32[1]
					dcX := dCoeffs32[0]
					dcB := dCoeffs32[2]
					cCols := info.coeffCols
					for y := 0; y <= yMaxY; y++ {
						rOff := y * cCols
						xStart := 0
						if y < cy {
							xStart = cx
						}
						for x := xStart; x <= yMaxX; x++ {
							pos := rOff + x
							if yv := dcY[pos]; yv != 0 {
								if cflX {
									dcX[pos] += kX * yv
								}
								if cflB {
									dcB[pos] += kB * yv
								}
							}
						}
					}
				}
			}
			lfN := info.coveredX * info.coveredY
			if cap(work.lfBuf) < lfN {
				work.lfBuf = make([]float64, lfN)
			}
			lfBlk := work.lfBuf[:lfN]
			if cap(work.sampBuf32) < size {
				work.sampBuf32 = make([]float32, size)
			}
			samples32 := work.sampBuf32[:size]
			needScratch := 0
			if max(info.rows, info.cols) >= 128 {
				needScratch = 3 * size
			} else if size > 256 {
				needScratch = 2 * size
			}
			if needScratch > 0 && cap(work.dctScratch32) < needScratch {
				work.dctScratch32 = make([]float32, needScratch)
			}
			for c := range 3 {
				if !active[c] {
					continue
				}
				chHS := vd.chanHShift[c]
				chVS := vd.chanVShift[c]
				gcx := gbx >> chHS
				gcy := gby >> chVS
				pw, ph := rc.ws[c], rc.hs[c]
				px0 := gcx*8 - rc.oxCh[c]
				py0 := gcy*8 - rc.oyCh[c]
				dc := dCoeffs32[c]
				if dc == nil {
					if cap(work.dcBuf32[c]) < size {
						work.dcBuf32[c] = make([]float32, size)
					}
					dc = work.dcBuf32[c][:size]
					clear(dc)
				}
				for dy := range info.coveredY {
					for dx := range info.coveredX {
						lfBlk[dy*info.coveredX+dx] = vd.lfPlanes[c][(gcy+dy)*vd.lfBlocksW[c]+(gcx+dx)]
					}
				}
				computeLLFF32(lfBlk, dt, dc)
				idct2DIntoF32(dc, samples32, info.rows, info.cols, work.dctScratch32)
				copyBlockF32(rc.planes[c], pw, ph, px0, py0, info.rows, info.cols, samples32)
			}
		}
	}
	fr.sync()
	return ed.finish(br)
}

// reconstructVarDCTPlanes 并行执行反量化、CfL色度预测、低频合并与逆DCT重建三通道浮点平面
// 入参: ctx 控制取消的Context, vd VarDCT帧数据结构, fh 当前帧头, hdr 码流头, workers 并发工作Goroutine数量
// 返回: [][]float32 重建后的三通道浮点图像平面, []int 各通道平面宽度, []int 各通道平面高度, error 并行处理或取消错误
func reconstructVarDCTPlanes(ctx context.Context, vd *vardctFrameData, fh *frameHeader, hdr *codestreamHeader, workers int) ([][]float32, []int, []int, error) {
	return reconstructVarDCTPlanesROI(ctx, vd, fh, hdr, workers, nil)
}

// reconstructVarDCTPlanesROI 并行执行VarDCT反量化与逆变换，结合偏置查表、非零包围盒与单精度SIMD IDCT加速重建
// 入参: ctx 控制取消的Context, vd VarDCT帧数据结构, fh 当前帧头, hdr 码流头, workers 并发工作Goroutine数量, roi 可选编码坐标系局部重建矩形（含色度子采样时左上角须对齐8<<maxShift）
// 返回: [][]float32 重建后的三通道浮点图像平面, []int 各通道平面宽度, []int 各通道平面高度, error 并行处理或取消错误
func reconstructVarDCTPlanesROI(ctx context.Context, vd *vardctFrameData, fh *frameHeader, hdr *codestreamHeader, workers int, roi *image.Rectangle) ([][]float32, []int, []int, error) {
	planes, ws, hs, _, err := reconstructVarDCTPlanesROIPooled(ctx, vd, fh, hdr, workers, roi, [3]bool{})
	return planes, ws, hs, err
}

// reconstructVarDCTPlanesROIPooled 并行执行VarDCT反量化与逆变换，并按pooled标记从分桶对象池分配临时输出平面
// 入参: ctx 控制取消的Context, vd VarDCT帧数据结构, fh 当前帧头, hdr 码流头, workers 并发工作Goroutine数量, roi 可选编码坐标系局部重建矩形, pooled 各通道是否使用分桶池化缓冲
// 返回: [][]float32 重建后的三通道浮点图像平面, []int 各通道平面宽度, []int 各通道平面高度, [3]*float32Buf 对应的池化缓冲句柄, error 并行处理或取消错误
func reconstructVarDCTPlanesROIPooled(ctx context.Context, vd *vardctFrameData, fh *frameHeader, hdr *codestreamHeader, workers int, roi *image.Rectangle, pooled [3]bool) ([][]float32, []int, []int, [3]*float32Buf, error) {
	codedW, codedH := fh.codedSize()
	gd := fh.groupDim()
	gxCount := (codedW + gd - 1) / gd
	gyCount := (codedH + gd - 1) / gd
	numGroups := gxCount * gyCount
	useLocal := roi != nil && !roi.Empty()
	ox, oy := 0, 0
	var oxCh, oyCh [3]int
	var planes [3][]float32
	var poolBufs [3]*float32Buf
	ws := make([]int, 3)
	hs := make([]int, 3)
	if useLocal {
		ox, oy = roi.Min.X, roi.Min.Y
		rw, rh := roi.Dx(), roi.Dy()
		for c := range 3 {
			chHS := vd.chanHShift[c]
			chVS := vd.chanVShift[c]
			oxCh[c] = ox >> chHS
			oyCh[c] = oy >> chVS
			ws[c] = (rw + (1 << chHS) - 1) >> chHS
			hs[c] = (rh + (1 << chVS) - 1) >> chVS
			n := ws[c] * hs[c]
			if pooled[c] {
				b := getFilterBuf(n)
				clear(b.data)
				planes[c] = b.data
				poolBufs[c] = b
			} else {
				planes[c] = make([]float32, n)
			}
		}
	} else {
		for c := range 3 {
			cw := (codedW + (1 << vd.chanHShift[c]) - 1) >> vd.chanHShift[c]
			ch := (codedH + (1 << vd.chanVShift[c]) - 1) >> vd.chanVShift[c]
			ws[c] = cw
			hs[c] = ch
			n := cw * ch
			if pooled[c] {
				b := getFilterBuf(n)
				clear(b.data)
				planes[c] = b.data
				poolBufs[c] = b
			} else {
				planes[c] = make([]float32, n)
			}
		}
	}
	roiW, roiH := codedW, codedH
	if useLocal {
		roiW, roiH = roi.Dx(), roi.Dy()
	}
	invGS := 65536.0 / float64(vd.quantizer.globalScale)
	qmScale := [3]float64{1.0, 1.0, 1.0}
	if hdr.xybEncoded {
		qmScale[0] = math.Pow(0.8, float64(int(fh.xQMScale)-2))
		qmScale[2] = math.Pow(0.8, float64(int(fh.bQMScale)-2))
	}
	oim := hdr.opsinMatrix
	biasLUT32, _ := buildVarDCTBiasLUT(oim)
	qbnF32 := float32(oim.QuantBiasNumerator)
	invColourFactor := 1.0 / float64(vd.corr.colourFactor)
	rf := fh.restoration
	err := runWorkers(ctx, workers, numGroups, func(_ context.Context, g int) error {
		gx := g % gxCount
		gy := g / gxCount
		x0 := gx * gd
		y0 := gy * gd
		gw := min(gd, codedW-x0)
		gh := min(gd, codedH-y0)
		if useLocal && (x0+gw <= ox || x0 >= ox+roiW || y0+gh <= oy || y0 >= oy+roiH) {
			return nil
		}
		bx0 := x0 / 8
		by0 := y0 / 8
		gbw := (gw + 7) / 8
		gbh := (gh + 7) / 8
		maxHS := max(vd.chanHShift[0], max(vd.chanHShift[1], vd.chanHShift[2]))
		maxVS := max(vd.chanVShift[0], max(vd.chanVShift[1], vd.chanVShift[2]))
		if vd.anySub {
			gbw = ((gbw + (1 << maxHS) - 1) >> maxHS) << maxHS
			gbh = ((gbh + (1 << maxVS) - 1) >> maxVS) << maxVS
		}
		work := getVarDCTWork()
		defer putVarDCTWork(work)
		var dqCache32 [17][3][]float32
		dq8x8 := [3][]float32{
			vd.dequant.matrixF32(0, 0),
			vd.dequant.matrixF32(0, 1),
			vd.dequant.matrixF32(0, 2),
		}
		dqCache32[0] = dq8x8
		var dc8 [3][64]float32
		var samp8 [64]float32
		for by := range gbh {
			for bx := range gbw {
				gbx := bx0 + bx
				gby := by0 + by
				gi := gby*vd.blocksW + gbx
				meta := vd.blockMeta[gi]
				if meta.hfMul <= 0 {
					meta.hfMul = 1
				}
				if rf.EPFIters > 0 {
					mulVal := invGS / float64(meta.hfMul)
					vd.sigmaMap[gi] = float32(mulVal * float64(rf.EPFQuantMul) * float64(rf.EPFSharpLUT[vd.sharpness[gi]]))
				}
				if !meta.isStart {
					continue
				}
				dt := int(meta.dctType)
				info := dctTypes[dt]
				if useLocal && !vd.anySub && (gbx*8+info.cols <= ox || gbx*8 >= ox+roiW || gby*8+info.rows <= oy || gby*8 >= oy+roiH) {
					continue
				}
				if useLocal && vd.anySub {
					spanX := info.cols << maxHS
					spanY := info.rows << maxVS
					if gbx*8+spanX <= ox || gbx*8 >= ox+roiW || gby*8+spanY <= oy || gby*8 >= oy+roiH {
						continue
					}
				}
				mulBase := invGS / float64(meta.hfMul)
				if !info.isLargeDCT || dt == dct8x8 {
					var active [3]bool
					var hasAC [3]bool
					var yLastPos int
					for c := range 3 {
						chHS := vd.chanHShift[c]
						chVS := vd.chanVShift[c]
						if (bx&((1<<chHS)-1)) != 0 || (by&((1<<chVS)-1)) != 0 {
							continue
						}
						active[c] = true
						gcx := gbx >> chHS
						gcy := gby >> chVS
						blkIdx := gcy*vd.lfBlocksW[c] + gcx
						var qArr []int32
						if vd.blockCoeffs[c] != nil {
							qArr = vd.blockCoeffs[c][blkIdx]
						}
						if qArr == nil {
							continue
						}
						hasAC[c] = true
						dc := &dc8[c]
						*dc = [64]float32{}
						b := vd.blockBounds[c][blkIdx]
						lastPos := int(b>>8)*8 + int(b&0xff)
						if c == 1 {
							yLastPos = lastPos
						}
						var dqMat []float32
						if dt == dct8x8 {
							dqMat = dq8x8[c]
						} else {
							dqMat = dqCache32[info.quantIdx][c]
							if dqMat == nil {
								dqMat = vd.dequant.matrixF32(info.quantIdx, c)
								dqCache32[info.quantIdx][c] = dqMat
							}
						}
						mulC := float32(mulBase * qmScale[c])
						lut := &biasLUT32[c]
						_ = qArr[lastPos]
						_ = dqMat[lastPos]
						for pos := 1; pos <= lastPos; pos++ {
							qv := qArr[pos]
							if qv == 0 {
								continue
							}
							var qf float32
							if uint32(qv+64) <= 128 {
								qf = lut[qv+64]
							} else {
								f := float32(qv)
								qf = f - qbnF32/f
							}
							dc[pos] = qf * mulC * dqMat[pos]
						}
					}
					if !vd.anySub && hasAC[1] {
						cIdx := (gby/8)*vd.corrW + (gbx / 8)
						kX := float32(float64(vd.corr.baseCorrX) + float64(vd.xFromY[cIdx])*invColourFactor)
						kB := float32(float64(vd.corr.baseCorrB) + float64(vd.bFromY[cIdx])*invColourFactor)
						cflX := active[0] && kX != 0
						cflB := active[2] && kB != 0
						if cflX && !hasAC[0] {
							dc8[0] = [64]float32{}
							hasAC[0] = true
						}
						if cflB && !hasAC[2] {
							dc8[2] = [64]float32{}
							hasAC[2] = true
						}
						if cflX || cflB {
							dcY := &dc8[1]
							dcX := &dc8[0]
							dcB := &dc8[2]
							for pos := 1; pos <= yLastPos; pos++ {
								if yv := dcY[pos]; yv != 0 {
									if cflX {
										dcX[pos] += kX * yv
									}
									if cflB {
										dcB[pos] += kB * yv
									}
								}
							}
						}
					}
					for c := range 3 {
						if !active[c] {
							continue
						}
						gcx := gbx >> vd.chanHShift[c]
						gcy := gby >> vd.chanVShift[c]
						pw, ph := ws[c], hs[c]
						px0 := gcx*8 - oxCh[c]
						py0 := gcy*8 - oyCh[c]
						dcVal := float32(vd.lfPlanes[c][gcy*vd.lfBlocksW[c]+gcx])
						if !hasAC[c] {
							fillBlockConstF32(planes[c], pw, ph, px0, py0, 8, 8, dcVal)
							continue
						}
						dc8[c][0] = dcVal
						if dt == dct8x8 {
							args := idctColF32Args{src: &dc8[c][0], dst: &samp8[0], c: &idctSIMDConstF32}
							idct2D8x8F32SIMD(&args)
						} else {
							transformSmallBlockF32(dc8[c][:], samp8[:], dt)
						}
						copyBlockF32(planes[c], pw, ph, px0, py0, 8, 8, samp8[:])
					}
					continue
				}
				size := info.rows * info.cols
				cx := info.coeffCols / 8
				cy := info.coeffRows / 8
				if info.isLargeDCT {
					var active [3]bool
					var hasAC [3]bool
					var dCoeffs32 [3][]float32
					var yMaxX, yMaxY int
					for c := range 3 {
						chHS := vd.chanHShift[c]
						chVS := vd.chanVShift[c]
						if (bx&((1<<chHS)-1)) != 0 || (by&((1<<chVS)-1)) != 0 {
							continue
						}
						active[c] = true
						gcx := gbx >> chHS
						gcy := gby >> chVS
						blkIdx := gcy*vd.lfBlocksW[c] + gcx
						var qArr []int32
						if vd.blockCoeffs[c] != nil {
							qArr = vd.blockCoeffs[c][blkIdx]
						}
						if qArr == nil {
							continue
						}
						hasAC[c] = true
						if cap(work.dcBuf32[c]) < size {
							work.dcBuf32[c] = make([]float32, size)
						}
						dc := work.dcBuf32[c][:size]
						clear(dc)
						b := vd.blockBounds[c][blkIdx]
						maxX := int(b & 0xff)
						maxY := int(b >> 8)
						if c == 1 {
							yMaxX, yMaxY = maxX, maxY
						}
						dqMat := dqCache32[info.quantIdx][c]
						if dqMat == nil {
							dqMat = vd.dequant.matrixF32(info.quantIdx, c)
							dqCache32[info.quantIdx][c] = dqMat
						}
						mulC := float32(mulBase * qmScale[c])
						lut := &biasLUT32[c]
						cCols := info.coeffCols
						for y := 0; y <= maxY; y++ {
							rOff := y * cCols
							xStart := 0
							if y < cy {
								xStart = cx
							}
							for x := xStart; x <= maxX; x++ {
								pos := rOff + x
								qv := qArr[pos]
								if qv == 0 {
									continue
								}
								var qf float32
								if uint32(qv+64) <= 128 {
									qf = lut[qv+64]
								} else {
									f := float32(qv)
									qf = f - qbnF32/f
								}
								dc[pos] = qf * mulC * dqMat[pos]
							}
						}
						dCoeffs32[c] = dc
					}
					if !vd.anySub && hasAC[1] && (active[0] || active[2]) {
						cIdx := (gby/8)*vd.corrW + (gbx / 8)
						kX := float32(float64(vd.corr.baseCorrX) + float64(vd.xFromY[cIdx])*invColourFactor)
						kB := float32(float64(vd.corr.baseCorrB) + float64(vd.bFromY[cIdx])*invColourFactor)
						cflX := active[0] && kX != 0
						cflB := active[2] && kB != 0
						if cflX && dCoeffs32[0] == nil {
							if cap(work.dcBuf32[0]) < size {
								work.dcBuf32[0] = make([]float32, size)
							}
							dc0 := work.dcBuf32[0][:size]
							clear(dc0)
							dCoeffs32[0] = dc0
							hasAC[0] = true
						}
						if cflB && dCoeffs32[2] == nil {
							if cap(work.dcBuf32[2]) < size {
								work.dcBuf32[2] = make([]float32, size)
							}
							dc2 := work.dcBuf32[2][:size]
							clear(dc2)
							dCoeffs32[2] = dc2
							hasAC[2] = true
						}
						if cflX || cflB {
							dcY := dCoeffs32[1]
							dcX := dCoeffs32[0]
							dcB := dCoeffs32[2]
							cCols := info.coeffCols
							for y := 0; y <= yMaxY; y++ {
								rOff := y * cCols
								xStart := 0
								if y < cy {
									xStart = cx
								}
								for x := xStart; x <= yMaxX; x++ {
									pos := rOff + x
									if yv := dcY[pos]; yv != 0 {
										if cflX {
											dcX[pos] += kX * yv
										}
										if cflB {
											dcB[pos] += kB * yv
										}
									}
								}
							}
						}
					}
					lfN := info.coveredX * info.coveredY
					if cap(work.lfBuf) < lfN {
						work.lfBuf = make([]float64, lfN)
					}
					lfBlk := work.lfBuf[:lfN]
					if cap(work.sampBuf32) < size {
						work.sampBuf32 = make([]float32, size)
					}
					samples32 := work.sampBuf32[:size]
					needScratch := 0
					if max(info.rows, info.cols) >= 128 {
						needScratch = 3 * size
					} else if size > 256 {
						needScratch = 2 * size
					}
					if needScratch > 0 && cap(work.dctScratch32) < needScratch {
						work.dctScratch32 = make([]float32, needScratch)
					}
					for c := range 3 {
						if !active[c] {
							continue
						}
						chHS := vd.chanHShift[c]
						chVS := vd.chanVShift[c]
						gcx := gbx >> chHS
						gcy := gby >> chVS
						pw, ph := ws[c], hs[c]
						px0 := gcx*8 - oxCh[c]
						py0 := gcy*8 - oyCh[c]
						dc := dCoeffs32[c]
						if dc == nil {
							if cap(work.dcBuf32[c]) < size {
								work.dcBuf32[c] = make([]float32, size)
							}
							dc = work.dcBuf32[c][:size]
							clear(dc)
						}
						for dy := range info.coveredY {
							for dx := range info.coveredX {
								lfBlk[dy*info.coveredX+dx] = vd.lfPlanes[c][(gcy+dy)*vd.lfBlocksW[c]+(gcx+dx)]
							}
						}
						computeLLFF32(lfBlk, dt, dc)
						idct2DIntoF32(dc, samples32, info.rows, info.cols, work.dctScratch32)
						copyBlockF32(planes[c], pw, ph, px0, py0, info.rows, info.cols, samples32)
					}
					continue
				}
			}
		}
		return nil
	})
	if err != nil {
		for c := range 3 {
			putFilterBuf(poolBufs[c])
		}
		return nil, nil, nil, [3]*float32Buf{}, err
	}
	return planes[:], ws, hs, poolBufs, nil
}

// reconstructVarDCTPlanesReduced 按2、4或8倍缩减倍率直接重建低分辨率VarDCT浮点平面以大幅降低峰值内存与逆变换开销
// 入参: ctx 控制取消的Context, vd VarDCT帧数据结构, fh 当前帧头, hdr 码流头, workers 并发工作Goroutine数量, ds 缩减倍率（2、4或8）
// 返回: [][]float32 缩减后的三通道浮点图像平面, int 输出宽度, int 输出高度, error 取消或并行处理错误
func reconstructVarDCTPlanesReduced(ctx context.Context, vd *vardctFrameData, fh *frameHeader, hdr *codestreamHeader, workers int, ds int) ([][]float32, int, int, error) {
	codedW, codedH := fh.codedSize()
	dw := (codedW + ds - 1) / ds
	dh := (codedH + ds - 1) / ds
	if ds >= 8 {
		planes := make([][]float32, 3)
		for c := range 3 {
			cw, ch := vd.lfBlocksW[c], vd.lfBlocksH[c]
			src := vd.lfPlanes[c]
			dst := make([]float32, dw*dh)
			if cw == dw && ch == dh {
				for i := range dst {
					dst[i] = float32(src[i])
				}
			} else {
				for y := range dh {
					sy := min(y>>vd.chanVShift[c], ch-1)
					sRow := src[sy*cw:]
					dRow := dst[y*dw:]
					for x := range dw {
						sx := min(x>>vd.chanHShift[c], cw-1)
						dRow[x] = float32(sRow[sx])
					}
				}
			}
			planes[c] = dst
		}
		return planes, dw, dh, nil
	}
	gd := fh.groupDim()
	gxCount := (codedW + gd - 1) / gd
	gyCount := (codedH + gd - 1) / gd
	numGroups := gxCount * gyCount
	var planes [3][]float32
	ws := make([]int, 3)
	hs := make([]int, 3)
	for c := range 3 {
		cw := (codedW + (1 << vd.chanHShift[c]) - 1) >> vd.chanHShift[c]
		ch := (codedH + (1 << vd.chanVShift[c]) - 1) >> vd.chanVShift[c]
		ws[c] = (cw + ds - 1) / ds
		hs[c] = (ch + ds - 1) / ds
		planes[c] = make([]float32, ws[c]*hs[c])
	}
	invGS := 65536.0 / float64(vd.quantizer.globalScale)
	qmScale := [3]float64{1.0, 1.0, 1.0}
	if hdr.xybEncoded {
		qmScale[0] = math.Pow(0.8, float64(int(fh.xQMScale)-2))
		qmScale[2] = math.Pow(0.8, float64(int(fh.bQMScale)-2))
	}
	oim := hdr.opsinMatrix
	_, biasLUT64 := buildVarDCTBiasLUT(oim)
	qbnF64 := float64(oim.QuantBiasNumerator)
	invColourFactor := 1.0 / float64(vd.corr.colourFactor)
	err := runWorkers(ctx, workers, numGroups, func(_ context.Context, g int) error {
		gx := g % gxCount
		gy := g / gxCount
		x0 := gx * gd
		y0 := gy * gd
		gw := min(gd, codedW-x0)
		gh := min(gd, codedH-y0)
		bx0 := x0 / 8
		by0 := y0 / 8
		gbw := (gw + 7) / 8
		gbh := (gh + 7) / 8
		maxHS := max(vd.chanHShift[0], max(vd.chanHShift[1], vd.chanHShift[2]))
		maxVS := max(vd.chanVShift[0], max(vd.chanVShift[1], vd.chanVShift[2]))
		if vd.anySub {
			gbw = ((gbw + (1 << maxHS) - 1) >> maxHS) << maxHS
			gbh = ((gbh + (1 << maxVS) - 1) >> maxVS) << maxVS
		}
		work := getVarDCTWork()
		defer putVarDCTWork(work)
		var fullSampBuf [64]float64
		for by := range gbh {
			for bx := range gbw {
				gbx := bx0 + bx
				gby := by0 + by
				gi := gby*vd.blocksW + gbx
				meta := vd.blockMeta[gi]
				if meta.hfMul <= 0 {
					meta.hfMul = 1
				}
				if !meta.isStart {
					continue
				}
				info := dctTypes[meta.dctType]
				size := info.rows * info.cols
				mulBase := invGS / float64(meta.hfMul)
				var dCoeffs [3][]float64
				cx := info.coeffCols / 8
				cy := info.coeffRows / 8
				var yMaxX, yMaxY int
				yHasAC := false
				for c := range 3 {
					chHS := vd.chanHShift[c]
					chVS := vd.chanVShift[c]
					if (bx&((1<<chHS)-1)) != 0 || (by&((1<<chVS)-1)) != 0 {
						continue
					}
					gcx := gbx >> chHS
					gcy := gby >> chVS
					blkIdx := gcy*vd.lfBlocksW[c] + gcx
					var qArr []int32
					if vd.blockCoeffs[c] != nil {
						qArr = vd.blockCoeffs[c][blkIdx]
					}
					if cap(work.dcBuf[c]) < size {
						work.dcBuf[c] = make([]float64, size)
					}
					dc := work.dcBuf[c][:size]
					clear(dc)
					if qArr != nil {
						b := vd.blockBounds[c][blkIdx]
						maxX := int(b & 0xff)
						maxY := int(b >> 8)
						if c == 1 {
							yMaxX, yMaxY = maxX, maxY
							yHasAC = true
						}
						dqMat := vd.dequant.matrix(info.quantIdx, c)
						mulC := mulBase * qmScale[c]
						lut := &biasLUT64[c]
						cCols := info.coeffCols
						for y := 0; y <= maxY; y++ {
							rOff := y * cCols
							xStart := 0
							if y < cy {
								xStart = cx
							}
							for x := xStart; x <= maxX; x++ {
								pos := rOff + x
								qv := qArr[pos]
								if qv == 0 {
									continue
								}
								var qf float64
								if uint32(qv+64) <= 128 {
									qf = lut[qv+64]
								} else {
									f := float64(qv)
									qf = f - qbnF64/f
								}
								dc[pos] = qf * mulC * dqMat[pos]
							}
						}
					}
					dCoeffs[c] = dc
				}
				if !vd.anySub && yHasAC && dCoeffs[1] != nil && (dCoeffs[0] != nil || dCoeffs[2] != nil) {
					cflX := dCoeffs[0] != nil
					cflB := dCoeffs[2] != nil
					cIdx := (gby/8)*vd.corrW + (gbx / 8)
					kX := float64(vd.corr.baseCorrX) + float64(vd.xFromY[cIdx])*invColourFactor
					kB := float64(vd.corr.baseCorrB) + float64(vd.bFromY[cIdx])*invColourFactor
					dcY, dcX, dcB := dCoeffs[1], dCoeffs[0], dCoeffs[2]
					cCols := info.coeffCols
					for y := 0; y <= yMaxY; y++ {
						rOff := y * cCols
						xStart := 0
						if y < cy {
							xStart = cx
						}
						for x := xStart; x <= yMaxX; x++ {
							pos := rOff + x
							if yv := dcY[pos]; yv != 0 {
								if cflX {
									dcX[pos] += kX * yv
								}
								if cflB {
									dcB[pos] += kB * yv
								}
							}
						}
					}
				}
				lfN := info.coveredX * info.coveredY
				if cap(work.lfBuf) < lfN {
					work.lfBuf = make([]float64, lfN)
				}
				lfBlk := work.lfBuf[:lfN]
				outR := max(1, info.rows/ds)
				outC := max(1, info.cols/ds)
				subN := outR * outC
				if cap(work.subCoeffBuf) < subN {
					work.subCoeffBuf = make([]float64, subN)
				}
				if cap(work.subSampBuf) < subN {
					work.subSampBuf = make([]float64, subN)
				}
				if subN > 64 && cap(work.dctScratch) < 2*subN {
					work.dctScratch = make([]float64, 2*subN)
				}
				subC := work.subCoeffBuf[:subN]
				subS := work.subSampBuf[:subN]
				for c := range 3 {
					if dCoeffs[c] == nil {
						continue
					}
					chHS := vd.chanHShift[c]
					chVS := vd.chanVShift[c]
					gcx := gbx >> chHS
					gcy := gby >> chVS
					for dy := range info.coveredY {
						for dx := range info.coveredX {
							lfBlk[dy*info.coveredX+dx] = vd.lfPlanes[c][(gcy+dy)*vd.lfBlocksW[c]+(gcx+dx)]
						}
					}
					computeLLF(lfBlk, int(meta.dctType), dCoeffs[c])
					if info.isLargeDCT {
						subCR, subCC := outR, outC
						if outR > outC {
							subCR, subCC = outC, outR
						}
						for sy := range subCR {
							sOff := sy * info.coeffCols
							dOff := sy * subCC
							for sx := range subCC {
								subC[dOff+sx] = dCoeffs[c][sOff+sx]
							}
						}
						idct2DInto(subC, subS, outR, outC, work.dctScratch)
					} else {
						transformCoeffsToSamplesInto(dCoeffs[c], fullSampBuf[:], int(meta.dctType), nil)
						invArea := 1.0 / float64(ds*ds)
						for dy := range outR {
							for dx := range outC {
								sum := 0.0
								for ky := range ds {
									rOff := (dy*ds + ky) * info.cols
									for kx := range ds {
										sum += fullSampBuf[rOff+dx*ds+kx]
									}
								}
								subS[dy*outC+dx] = sum * invArea
							}
						}
					}
					pw, ph := ws[c], hs[c]
					px0 := (gcx * 8) / ds
					py0 := (gcy * 8) / ds
					dst := planes[c]
					for dy := range outR {
						ty := py0 + dy
						if ty >= ph {
							break
						}
						dRow := dst[ty*pw:]
						sRow := subS[dy*outC:]
						for dx := range outC {
							tx := px0 + dx
							if tx >= pw {
								break
							}
							dRow[tx] = float32(sRow[dx])
						}
					}
				}
			}
		}
		return nil
	})
	if err != nil {
		return nil, 0, 0, err
	}
	if vd.anySub {
		for c := range 3 {
			if ws[c] != dw || hs[c] != dh {
				planes[c] = upsampleBilinearPlane(planes[c], ws[c], hs[c], dw, dh)
			}
		}
	}
	return planes[:], dw, dh, nil
}

// alloc 从当前工作线程连续slab中切出长度为size的int32切片
// 入参: size 所需系数元素数量
// 返回: []int32 切分出的系数切片
func (a *vardctInt32SlabAlloc) alloc(size int) []int32 {
	if a.cur == nil || a.pos+size > len(a.cur.data) {
		need := max(size, vardctSlabSize)
		if need > vardctMaxSlabCap && size <= vardctMaxSlabCap {
			need = vardctMaxSlabCap
		}
		a.cur = getVarDCTInt32SlabRaw(need)
		a.pos = 0
		a.slabs = append(a.slabs, a.cur)
	}
	out := a.cur.data[a.pos : a.pos+size : a.pos+size]
	a.pos += size
	return out
}

// flush 将当前工作线程借出的全部slab批量注册到帧数据待统一释放
// 入参: vd 目标VarDCT帧数据指针
func (a *vardctInt32SlabAlloc) flush(vd *vardctFrameData) {
	if len(a.slabs) == 0 {
		return
	}
	vd.slabMu.Lock()
	vd.coeffSlabs = append(vd.coeffSlabs, a.slabs...)
	vd.slabMu.Unlock()
	a.slabs = nil
	a.cur = nil
	a.pos = 0
}

// releaseCoeffs 在VarDCT像素平面重建完成后立即归还高频系数大块与熵解码表并清空低频与块元数据引用，仅保留sigmaMap供后续EPF滤波使用
func (vd *vardctFrameData) releaseCoeffs() {
	if vd == nil {
		return
	}
	vd.slabMu.Lock()
	slabs := vd.coeffSlabs
	vd.coeffSlabs = nil
	vd.slabMu.Unlock()
	vd.blockCoeffs = [3][][]int32{}
	vd.blockBounds = [3][]uint16{}
	vd.lfPlanes = [3][]float64{}
	vd.lfQuant = [3][]int32{}
	vd.blockMeta = nil
	vd.xFromY = nil
	vd.bFromY = nil
	vd.sharpness = nil
	vd.dequant = nil
	for i := range vd.hfPasses {
		if vd.hfPasses[i].ed != nil {
			vd.hfPasses[i].ed.release()
			vd.hfPasses[i].ed = nil
		}
	}
	vd.hfPasses = nil
	for _, b := range slabs {
		if b != nil && cap(b.data) <= vardctMaxSlabCap {
			vardctSlabPool.Put(b)
		}
	}
}

// release 释放VarDCT帧全部系数缓冲与sigmaMap滤波强度图
func (vd *vardctFrameData) release() {
	if vd == nil {
		return
	}
	vd.releaseCoeffs()
	vd.sigmaMap = nil
}

// blockContext 根据通道、系数扫描顺序、高频量化值与低频量化值计算当前块的熵编码上下文索引
// 入参: c 通道索引, orderID 系数扫描顺序编号, qf 块高频量化乘数, qdc 三通道量化直流值, useLFFrame 是否使用独立LF帧
// 返回: int 映射后的块上下文索引
func (b *blockCtxMap) blockContext(c, orderID int, qf int32, qdc [3]int32, useLFFrame bool) int {
	chPart := 2
	if c < 2 {
		chPart = c ^ 1
	}
	idx := chPart*13 + orderID
	idx *= len(b.qfThresholds) + 1
	for _, t := range b.qfThresholds {
		if qf > t {
			idx++
		}
	}
	for i := range 3 {
		idx *= len(b.lfThresholds[i]) + 1
	}
	lfIdx := 0
	if !useLFFrame {
		for _, t := range b.lfThresholds[0] {
			if qdc[0] > t {
				lfIdx++
			}
		}
		lfIdx *= len(b.lfThresholds[2]) + 1
		for _, t := range b.lfThresholds[2] {
			if qdc[2] > t {
				lfIdx++
			}
		}
		lfIdx *= len(b.lfThresholds[1]) + 1
		for _, t := range b.lfThresholds[1] {
			if qdc[1] > t {
				lfIdx++
			}
		}
	}
	return int(b.ctxMap[idx+lfIdx])
}

// matrix 按需返回指定变换类型编号与通道的反量化矩阵，未自定义时懒加载对应默认矩阵
// 入参: idx 量化矩阵类型编号（0至16）, c 通道索引（0至2）
// 返回: []float64 对应反量化步长矩阵切片
func (dm *dequantMatrices) matrix(idx, c int) []float64 {
	if dm != nil {
		if m := dm.mats[idx][c]; m != nil {
			return m
		}
	}
	def, _ := getDefaultQuantMatrix(idx)
	return def[c]
}

// matrixF32 按需返回指定变换类型编号与通道的单精度反量化矩阵，未自定义时懒加载对应默认矩阵
// 入参: idx 量化矩阵类型编号（0至16）, c 通道索引（0至2）
// 返回: []float32 对应单精度反量化步长矩阵切片
func (dm *dequantMatrices) matrixF32(idx, c int) []float32 {
	if dm != nil {
		if m := dm.matsF32[idx][c]; m != nil {
			return m
		}
		if src := dm.mats[idx][c]; src != nil {
			mf := make([]float32, len(src))
			for i, v := range src {
				mf[i] = float32(v)
			}
			dm.matsF32[idx][c] = mf
			return mf
		}
	}
	_, _ = getDefaultQuantMatrix(idx)
	return defaultQuantCachedF32[idx][c]
}

// invMatrix 按需返回指定变换类型编号与通道的反量化步长倒数矩阵，用于编码端无除法量化查表
// 入参: idx 量化矩阵类型编号（0至16）, c 通道索引（0至2）
// 返回: []float64 对应反量化步长倒数矩阵切片
func (dm *dequantMatrices) invMatrix(idx, c int) []float64 {
	if dm != nil {
		if m := dm.invMats[idx][c]; m != nil {
			return m
		}
		if src := dm.mats[idx][c]; src != nil {
			inv := make([]float64, len(src))
			for i, v := range src {
				if v > 0 {
					inv[i] = 1.0 / v
				}
			}
			dm.invMats[idx][c] = inv
			return inv
		}
	}
	_, _ = getDefaultQuantMatrix(idx)
	return defaultInvQuantCached[idx][c]
}

// invMatrixF32 按需返回指定变换类型编号与通道的单精度反量化步长倒数矩阵，供float32编码量化SIMD查表
// 入参: idx 量化矩阵类型编号（0至16）, c 通道索引（0至2）
// 返回: []float32 对应单精度反量化步长倒数矩阵切片
func (dm *dequantMatrices) invMatrixF32(idx, c int) []float32 {
	if dm != nil {
		if m := dm.invMatsF32[idx][c]; m != nil {
			return m
		}
		if src := dm.mats[idx][c]; src != nil {
			inv := make([]float32, len(src))
			for i, v := range src {
				if v > 0 {
					inv[i] = float32(1.0 / v)
				}
			}
			dm.invMatsF32[idx][c] = inv
			return inv
		}
	}
	_, _ = getDefaultQuantMatrix(idx)
	return defaultInvQuantCachedF32[idx][c]
}
