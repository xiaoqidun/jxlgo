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
	"math/bits"
	"sync"
	"sync/atomic"
)

// filterPlanePoolMinBits等常量定义滤波器对象池容量范围、行带分块尺寸与行填充边距
const (
	filterPlanePoolMinBits = 10
	filterPlanePoolMaxBits = 22
	filterPlanePoolBuckets = filterPlanePoolMaxBits - filterPlanePoolMinBits + 1
	filterPlanePoolMaxLen  = 1 << filterPlanePoolMaxBits
	filterTileW            = 256
	filterChunkH           = 256
	filterRowPad           = 8
	filterWideThresh       = 1024
)

// epfCrossCoords、epfStep0Coords与filterBufPools保存EPF邻域偏移表及滤波临时缓冲对象池
var (
	epfCrossCoords = [5][2]int{{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}}
	epfStep0Coords = [13][2]int{
		{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1},
		{1, -1}, {1, 1}, {-1, 1}, {-1, -1},
		{-2, 0}, {2, 0}, {0, 2}, {0, -2},
	}
	filterBufPools [filterPlanePoolBuckets]sync.Pool
	filterPipePool sync.Pool
	epfSkipInvF32  = math.Float32frombits(0x7f800000)
)

// float32Buf 包装临时浮点切片指针以避免sync.Pool装箱逃逸
type float32Buf struct {
	data []float32
}

// filterPlan 描述Gaborish与EPF多阶段融合流水线的激活状态、权重系数与依赖半径
type filterPlan struct {
	nCh       int
	w         int
	h         int
	doGab     bool
	doEPF     bool
	doE0      bool
	doE1      bool
	doE2      bool
	gabActive [3]bool
	wc        [3]float32
	wa        [3]float32
	wd        [3]float32
	isVarDCT  bool
	sigmaMap  []float32
	sigmaW    int
	modSigma  float32
	stepSM    [3]float32
	s0        float32
	s1        float32
	s2        float32
	sSum      float32
	borderMul float32
	rAfterE1  int
	rAfterE0  int
	rAfterGab int
	totalR    int
	delay     int
}

// filterRowSource 抽象单行源数据读取视图，支持从主平面与上下边界原图快照无竞争读取
type filterRowSource struct {
	planes      [][]float32
	w           int
	h           int
	seam        [][]float32
	seamY0      int
	seamRows    int
	botSeam     [][]float32
	botSeamY0   int
	botSeamRows int
}

// filterPipeState 保存单个列块在融合流水线执行期间的环形行缓冲与阶段推进游标
type filterPipeState struct {
	plan      *filterPlan
	src       *filterRowSource
	x0        int
	x1        int
	baseX     int
	bufSpan   int
	stride    int
	inBuf     *float32Buf
	inRing    [3][8][]float32
	gabRing   [3][8][]float32
	e0Ring    [3][8][]float32
	e1Ring    [3][4][]float32
	hRing     [4][]float32
	vRing     [8][]float32
	zeroRow   []float32
	delayRing [3][4][]float32
	outRow    [3][]float32
	invBuf    []float32
	inLoaded  int
	gabDone   int
	e0Done    int
	hvDone    int
	e1Done    int
	gX0       int
	gX1       int
	e0X0      int
	e0X1      int
	e1X0      int
	e1X1      int
	hvX0      int
	hvX1      int
}

// filterBufBucket 计算浮点切片长度对应的对象池分桶编号，超出上限返回-1
// 入参: n 浮点元素数量
// 返回: int 分桶索引（-1表示不可池化）
func filterBufBucket(n int) int {
	if n <= 0 || n > filterPlanePoolMaxLen {
		return -1
	}
	b := bits.Len(uint(n - 1))
	if b < filterPlanePoolMinBits {
		return 0
	}
	return b - filterPlanePoolMinBits
}

// getFilterBuf 从分桶对象池获取或分配长度为n的临时浮点缓冲
// 入参: n 所需浮点元素数量
// 返回: *float32Buf 可用的浮点缓冲指针
func getFilterBuf(n int) *float32Buf {
	if idx := filterBufBucket(n); idx >= 0 {
		if b, ok := filterBufPools[idx].Get().(*float32Buf); ok {
			if cap(b.data) >= n {
				b.data = b.data[:n]
				return b
			}
			filterBufPools[idx].Put(b)
		}
	}
	return &float32Buf{data: make([]float32, n)}
}

// putFilterBuf 按容量上限将临时浮点缓冲归还对应分桶对象池
// 入参: b 待归还的浮点缓冲指针
func putFilterBuf(b *float32Buf) {
	if b == nil {
		return
	}
	c := cap(b.data)
	if idx := filterBufBucket(c); idx >= 0 {
		b.data = b.data[:c]
		filterBufPools[idx].Put(b)
	}
}

// absf32 无分支清除IEEE-754单精度浮点符号位计算绝对值
// 入参: v 单精度浮点数
// 返回: float32 绝对值结果
func absf32(v float32) float32 {
	return math.Float32frombits(math.Float32bits(v) & 0x7fffffff)
}

// mirrorCoord 对越界坐标按边界镜像反射映射回[0,size)有效区间
// 入参: x 原始一维坐标, size 维度长度
// 返回: int 镜像映射后的有效坐标
func mirrorCoord(x, size int) int {
	if size <= 1 {
		return 0
	}
	for x < 0 || x >= size {
		if x < 0 {
			x = -x - 1
		} else {
			x = 2*size - 1 - x
		}
	}
	return x
}

// simpleUpsampleHInto 使用0.25与0.75双抽头权重将浮点平面水平2倍上采样写入目标缓冲，剥离头尾镜像边界并对中段执行SIMD与多核加速
// 入参: dst 目标平面切片（长度至少dstW*h）, src 源通道平面, w 源平面宽度, h 平面高度, dstW 目标宽度
func simpleUpsampleHInto(dst, src []float32, w, h, dstW int) {
	if w <= 0 || h <= 0 || dstW <= 0 {
		return
	}
	if w <= 2 || dstW < 4 {
		for y := range h {
			sRow := src[y*w : (y+1)*w]
			dRow := dst[y*dstW : (y+1)*dstW]
			for x := range w {
				a := sRow[mirrorCoord(x-1, w)]
				b := sRow[x]
				c := sRow[mirrorCoord(x+1, w)]
				dx := x * 2
				if dx < dstW {
					dRow[dx] = 0.25*a + 0.75*b
				}
				if dx+1 < dstW {
					dRow[dx+1] = 0.75*b + 0.25*c
				}
			}
		}
		return
	}
	xMax := min(w-2, (dstW-2)/2)
	midN := xMax
	parallelRows(dstW, h, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			sRow := src[y*w : (y+1)*w]
			dRow := dst[y*dstW : (y+1)*dstW]
			s0 := sRow[0]
			dRow[0] = 0.25*s0 + 0.75*s0
			dRow[1] = 0.75*s0 + 0.25*sRow[1]
			if midN > 0 {
				ua := upsampleH2xRowArgs{src: &sRow[1], dst: &dRow[2], n: int64(midN)}
				upsampleH2xRowSIMD(&ua)
			}
			for x := xMax + 1; x < w; x++ {
				dx := x * 2
				if dx >= dstW {
					break
				}
				a := sRow[mirrorCoord(x-1, w)]
				b := sRow[x]
				c := sRow[mirrorCoord(x+1, w)]
				dRow[dx] = 0.25*a + 0.75*b
				if dx+1 < dstW {
					dRow[dx+1] = 0.75*b + 0.25*c
				}
			}
		}
	})
}

// simpleUpsampleVInto 使用0.25与0.75双抽头权重将浮点平面垂直2倍上采样写入目标缓冲，剥离首尾镜像行并对主体执行SIMD与多核加速
// 入参: dst 目标平面切片（长度至少w*dstH）, src 源通道平面, w 源平面宽度, h 源平面高度, dstH 目标高度
func simpleUpsampleVInto(dst, src []float32, w, h, dstH int) {
	if w <= 0 || h <= 0 || dstH <= 0 {
		return
	}
	yLimit := min(h, (dstH+1)/2)
	parallelRows(w, yLimit, func(y0, y1 int) {
		for y := y0; y < y1; y++ {
			yA := y - 1
			if y == 0 {
				yA = 0
			}
			yC := y + 1
			if y == h-1 {
				yC = h - 1
			}
			rA := src[yA*w : (yA+1)*w]
			rB := src[y*w : (y+1)*w]
			rC := src[yC*w : (yC+1)*w]
			dy := y * 2
			if dy+1 < dstH {
				d0 := dst[dy*w : (dy+1)*w]
				d1 := dst[(dy+1)*w : (dy+2)*w]
				ua := upsampleV2xRowArgs{rA: &rA[0], rB: &rB[0], rC: &rC[0], d0: &d0[0], d1: &d1[0], n: int64(w)}
				upsampleV2xRowSIMD(&ua)
				continue
			}
			if dy < dstH {
				d0 := dst[dy*w : (dy+1)*w]
				for x := range w {
					d0[x] = 0.25*rA[x] + 0.75*rB[x]
				}
			}
		}
	})
}

// applyJPEGUpsampling 按JPEG色度子采样配置对前三通道就地执行上采样对齐至目标尺寸
// 入参: planes 通道平面切片, ws 各通道宽度切片, hs 各通道高度切片, jpegUp 三通道JPEG上采样模式, targetW 目标宽度, targetH 目标高度
func applyJPEGUpsampling(planes [][]float32, ws, hs []int, jpegUp [3]uint8, targetW, targetH int) {
	applyJPEGUpsamplingPooled(planes, ws, hs, jpegUp, targetW, targetH, false)
}

// applyJPEGUpsamplingPooled 按JPEG色度子采样配置对前三通道执行池化上采样对齐至目标尺寸，并按需池化最终输出平面
// 入参: planes 通道平面切片, ws 各通道宽度切片, hs 各通道高度切片, jpegUp 三通道JPEG上采样模式, targetW 目标宽度, targetH 目标高度, poolOut 是否将最终上采样输出平面也从对象池分配
// 返回: [3]*float32Buf 当poolOut为真时返回各通道池化输出缓冲句柄
func applyJPEGUpsamplingPooled(planes [][]float32, ws, hs []int, jpegUp [3]uint8, targetW, targetH int, poolOut bool) [3]*float32Buf {
	var outBufs [3]*float32Buf
	var fhS, fvS [3]int
	maxH, maxV := 0, 0
	for c := range 3 {
		switch jpegUp[c] {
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
		needH := maxH - fhS[c]
		needV := maxV - fvS[c]
		if needH == 0 && needV == 0 {
			continue
		}
		cur := planes[c]
		cw, ch := ws[c], hs[c]
		if needH > 0 && needV > 0 {
			tmp := getFilterBuf(targetW * ch)
			simpleUpsampleHInto(tmp.data, cur, cw, ch, targetW)
			var dst []float32
			if poolOut {
				ob := getFilterBuf(targetW * targetH)
				dst = ob.data
				outBufs[c] = ob
			} else {
				dst = make([]float32, targetW*targetH)
			}
			simpleUpsampleVInto(dst, tmp.data, targetW, ch, targetH)
			putFilterBuf(tmp)
			planes[c] = dst
			ws[c] = targetW
			hs[c] = targetH
			continue
		}
		if needH > 0 {
			var dst []float32
			if poolOut {
				ob := getFilterBuf(targetW * ch)
				dst = ob.data
				outBufs[c] = ob
			} else {
				dst = make([]float32, targetW*ch)
			}
			simpleUpsampleHInto(dst, cur, cw, ch, targetW)
			cur = dst
			cw = targetW
		}
		if needV > 0 {
			var dst []float32
			if poolOut {
				ob := getFilterBuf(cw * targetH)
				dst = ob.data
				outBufs[c] = ob
			} else {
				dst = make([]float32, cw*targetH)
			}
			simpleUpsampleVInto(dst, cur, cw, ch, targetH)
			cur = dst
			ch = targetH
		}
		planes[c] = cur
		ws[c] = cw
		hs[c] = ch
	}
	return outBufs
}

// buildFilterPlan 根据滤波器配置与平面维度构建融合流水线执行计划
// 入参: planes 通道平面切片, w 平面宽度, h 平面高度, rf 恢复滤波器配置, isVarDCT 是否为VarDCT帧, sigmaMap 块强度图, sigmaW 强度图块列数
// 返回: filterPlan 融合流水线执行计划, bool 是否存在激活阶段
func buildFilterPlan(planes [][]float32, w, h int, rf RestorationFilter, isVarDCT bool, sigmaMap []float32, sigmaW int) (filterPlan, bool) {
	if w <= 0 || h <= 0 || len(planes) == 0 {
		return filterPlan{}, false
	}
	nCh := 3
	if len(planes) == 1 {
		nCh = 1
	}
	var fp filterPlan
	fp.nCh = nCh
	fp.w = w
	fp.h = h
	if rf.Gaborish {
		for c := range nCh {
			w1 := float64(rf.GabWeights[c][0])
			w2 := float64(rf.GabWeights[c][1])
			denom := 1.0 + 4.0*w1 + 4.0*w2
			if math.Abs(denom) < 1e-8 {
				continue
			}
			invSum := 1.0 / denom
			fp.wc[c] = float32(invSum)
			fp.wa[c] = float32(w1 * invSum)
			fp.wd[c] = float32(w2 * invSum)
			fp.gabActive[c] = true
			fp.doGab = true
		}
	}
	modSigma := rf.EPFSigmaModular
	if !(modSigma > 0) {
		modSigma = 0
	}
	if rf.EPFIters > 0 && (isVarDCT || modSigma >= 0.3) {
		fp.doEPF = true
		fp.doE0 = rf.EPFIters == 3
		fp.doE1 = true
		fp.doE2 = rf.EPFIters >= 2
		fp.isVarDCT = isVarDCT
		fp.sigmaMap = sigmaMap
		fp.sigmaW = sigmaW
		fp.modSigma = modSigma
		fourOneMinusInvSqrt2 := 4.0 * (1.0 - math.Sqrt(0.5))
		fp.stepSM = [3]float32{
			float32(1.65 * float64(rf.EPFPass0Scale) * fourOneMinusInvSqrt2),
			float32(1.65 * fourOneMinusInvSqrt2),
			float32(1.65 * float64(rf.EPFPass2Scale) * fourOneMinusInvSqrt2),
		}
		fp.s0 = rf.EPFChannelScale[0]
		fp.s1 = rf.EPFChannelScale[1]
		fp.s2 = rf.EPFChannelScale[2]
		fp.sSum = fp.s0 + fp.s1 + fp.s2
		fp.borderMul = rf.EPFBorderSADMul
	}
	if !fp.doGab && !fp.doEPF {
		return fp, false
	}
	if fp.doE2 {
		fp.rAfterE1 = 1
	}
	fp.rAfterE0 = fp.rAfterE1
	if fp.doE1 {
		fp.rAfterE0 += 2
	}
	fp.rAfterGab = fp.rAfterE0
	if fp.doE0 {
		fp.rAfterGab += 3
	}
	fp.totalR = fp.rAfterGab
	if fp.doGab {
		fp.totalR++
	}
	rFirst := 1
	if fp.doGab {
		rFirst = 1
	} else if fp.doE0 {
		rFirst = 3
	} else if fp.doE1 {
		rFirst = 2
	}
	rRest := fp.totalR - rFirst
	if rFirst > rRest {
		fp.delay = rFirst - rRest
	}
	return fp, true
}

// applyGaborish 使用融合行带流水线与SIMD内核对单通道或三通道平面应用3x3对称Gaborish去模糊卷积
// 入参: planes 通道浮点平面切片（长度1或3）, w 平面宽度, h 平面高度, rf 恢复滤波器配置, workers 并发工作Goroutine数量
func applyGaborish(planes [][]float32, w, h int, rf RestorationFilter, workers int) {
	if !rf.Gaborish || w <= 0 || h <= 0 {
		return
	}
	rfOnly := rf
	rfOnly.EPFIters = 0
	applyRestorationFilters(planes, w, h, rfOnly, false, nil, 0, workers)
}

// applyEPF 使用融合行带流水线与SIMD内核对单通道或三通道平面执行多步边缘保持滤波
// 入参: planes 通道浮点平面切片（长度1或3）, w 平面宽度, h 平面高度, rf 恢复滤波器配置, isVarDCT 是否为VarDCT编码帧, sigmaMap 按8x8块存储的滤波强度图, sigmaW 强度图块列数, workers 并发工作Goroutine数量
func applyEPF(planes [][]float32, w, h int, rf RestorationFilter, isVarDCT bool, sigmaMap []float32, sigmaW int, workers int) {
	if rf.EPFIters == 0 || w <= 0 || h <= 0 {
		return
	}
	rfOnly := rf
	rfOnly.Gaborish = false
	applyRestorationFilters(planes, w, h, rfOnly, isVarDCT, sigmaMap, sigmaW, workers)
}

// getFilterPipeState 从对象池获取复用的融合流水线状态结构体
// 返回: *filterPipeState 流水线状态指针
func getFilterPipeState() *filterPipeState {
	if ps, ok := filterPipePool.Get().(*filterPipeState); ok {
		return ps
	}
	return &filterPipeState{}
}

// putFilterPipeState 释放内部缓冲后将融合流水线状态结构体归还对象池
// 入参: ps 待归还的流水线状态指针
func putFilterPipeState(ps *filterPipeState) {
	if ps == nil {
		return
	}
	ps.release()
	ps.plan = nil
	ps.src = nil
	filterPipePool.Put(ps)
}

// applyRestorationFilters 将Gaborish与EPF Step0/1/2融合为单趟环形行带流水线就地执行以最小化临时内存并提升缓存命中率
// 入参: planes 通道浮点平面切片（长度1或3）, w 平面宽度, h 平面高度, rf 恢复滤波器配置, isVarDCT 是否为VarDCT编码帧, sigmaMap 按8x8块存储的滤波强度图, sigmaW 强度图块列数, workers 并发工作Goroutine数量
func applyRestorationFilters(planes [][]float32, w, h int, rf RestorationFilter, isVarDCT bool, sigmaMap []float32, sigmaW int, workers int) {
	fp, ok := buildFilterPlan(planes, w, h, rf, isVarDCT, sigmaMap, sigmaW)
	if !ok {
		return
	}
	if fp.doGab && !fp.doEPF {
		runGaborishOnly(&fp, planes, workers)
		return
	}
	if w <= filterWideThresh {
		minStripH := max(16, 2*fp.totalR+2)
		availW := 1
		if workers != 1 && w*h >= 4096 {
			availW = resolveWorkers(workers, max(1, w/filterTileW))
		}
		if availW <= 1 || h/minStripH >= availW || w < 2*filterTileW {
			runFilterNarrow(&fp, planes, workers)
			return
		}
	}
	runFilterWideTiled(&fp, planes, workers)
}

// gaborishRowDirect 直接从源平面计算单行3x3对称Gaborish并写入目标缓冲，零源行拷贝
// 入参: src 源通道平面, w 平面宽度, h 平面高度, y 当前行号, wc 中心权重, wa 邻域权重, wd 对角权重, dst 目标行缓冲
func gaborishRowDirect(src []float32, w, h, y int, wc, wa, wd float32, dst []float32) {
	ym := (y - 1) * w
	if y == 0 {
		ym = 0
	}
	y0 := y * w
	yp := (y + 1) * w
	if y+1 >= h {
		yp = (h - 1) * w
	}
	rM := src[ym : ym+w]
	r0 := src[y0 : y0+w]
	rP := src[yp : yp+w]
	if w == 1 {
		adj := (rM[0] + rP[0]) + (r0[0] + r0[0])
		diag := (rM[0] + rM[0]) + (rP[0] + rP[0])
		dst[0] = (wc*r0[0] + wa*adj) + wd*diag
		return
	}
	adj0 := (rM[0] + rP[0]) + (r0[0] + r0[1])
	diag0 := (rM[0] + rM[1]) + (rP[0] + rP[1])
	dst[0] = (wc*r0[0] + wa*adj0) + wd*diag0
	if w > 2 {
		args := gaborishRowArgs{
			rM:  &rM[1],
			r0:  &r0[1],
			rP:  &rP[1],
			dst: &dst[1],
			n:   int64(w - 2),
			wc:  wc,
			wa:  wa,
			wd:  wd,
		}
		gaborishRowSIMD(&args)
	}
	last := w - 1
	adjL := (rM[last] + rP[last]) + (r0[last-1] + r0[last])
	diagL := (rM[last-1] + rM[last]) + (rP[last-1] + rP[last])
	dst[last] = (wc*r0[last] + wa*adjL) + wd*diagL
}

// runGaborishOnly 使用仅2行每核延迟环形缓冲与单轮屏障直读直算执行纯Gaborish就地滤波
// 入参: fp 执行计划, planes 通道浮点平面切片, workers 并发工作Goroutine数量
func runGaborishOnly(fp *filterPlan, planes [][]float32, workers int) {
	w, h, nCh := fp.w, fp.h, fp.nCh
	maxStrips := h / 16
	nw := 1
	if workers != 1 && w*h >= 8192 && maxStrips >= 2 {
		nw = resolveWorkers(workers, maxStrips)
	}
	if nw <= 1 {
		rowBuf := getFilterBuf(2 * w)
		defer putFilterBuf(rowBuf)
		r0, r1 := rowBuf.data[:w], rowBuf.data[w:2*w]
		for c := range nCh {
			if !fp.gabActive[c] {
				continue
			}
			src := planes[c]
			wc, wa, wd := fp.wc[c], fp.wa[c], fp.wd[c]
			gaborishRowDirect(src, w, h, 0, wc, wa, wd, r0)
			for y := 1; y < h; y++ {
				gaborishRowDirect(src, w, h, y, wc, wa, wd, r1)
				copy(src[(y-1)*w:y*w], r0)
				r0, r1 = r1, r0
			}
			copy(src[(h-1)*w:h*w], r0)
		}
		return
	}
	var startsBuf [65]int
	starts := startsBuf[:nw+1]
	if nw > 64 {
		starts = make([]int, nw+1)
	}
	for t := range nw {
		starts[t] = (h * t) / nw
	}
	starts[nw] = h
	seamBuf := getFilterBuf((nw - 1) * w * nCh)
	defer putFilterBuf(seamBuf)
	var b1, wg sync.WaitGroup
	b1.Add(nw)
	wg.Add(nw)
	for t := range nw {
		go func(tid int) {
			defer wg.Done()
			y0, y1 := starts[tid], starts[tid+1]
			func() {
				defer b1.Done()
				if tid > 0 {
					base := (tid - 1) * w * nCh
					for c := range nCh {
						if !fp.gabActive[c] {
							continue
						}
						off := base + c*w
						gaborishRowDirect(planes[c], w, h, y0, fp.wc[c], fp.wa[c], fp.wd[c], seamBuf.data[off:off+w])
					}
				}
			}()
			b1.Wait()
			rowBuf := getFilterBuf(2 * w)
			defer putFilterBuf(rowBuf)
			r0, r1 := rowBuf.data[:w], rowBuf.data[w:2*w]
			ys := y0
			if tid > 0 {
				ys = y0 + 1
			}
			if ys >= y1 {
				return
			}
			for c := range nCh {
				if !fp.gabActive[c] {
					continue
				}
				src := planes[c]
				wc, wa, wd := fp.wc[c], fp.wa[c], fp.wd[c]
				gaborishRowDirect(src, w, h, ys, wc, wa, wd, r0)
				for y := ys + 1; y < y1; y++ {
					gaborishRowDirect(src, w, h, y, wc, wa, wd, r1)
					copy(src[(y-1)*w:y*w], r0)
					r0, r1 = r1, r0
				}
				copy(src[(y1-1)*w:y1*w], r0)
			}
		}(t)
	}
	wg.Wait()
	for tid := 1; tid < nw; tid++ {
		y0 := starts[tid]
		base := (tid - 1) * w * nCh
		for c := range nCh {
			if !fp.gabActive[c] {
				continue
			}
			off := base + c*w
			copy(planes[c][y0*w:(y0+1)*w], seamBuf.data[off:off+w])
		}
	}
}

// runFilterNarrow 对宽度不超过1024的图像按水平条带单轮双屏障并发执行就地融合流水线
// 入参: fp 融合流水线执行计划, planes 通道浮点平面切片, workers 并发工作Goroutine数量
func runFilterNarrow(fp *filterPlan, planes [][]float32, workers int) {
	w, h, nCh, r := fp.w, fp.h, fp.nCh, fp.totalR
	minStripH := max(16, 2*r+2)
	maxStrips := h / minStripH
	nw := 1
	if workers != 1 && w*h >= 4096 && maxStrips >= 2 {
		nw = resolveWorkers(workers, maxStrips)
	}
	src := filterRowSource{planes: planes, w: w, h: h}
	if nw <= 1 {
		ps := getFilterPipeState()
		ps.init(fp, &src, 0, w)
		defer putFilterPipeState(ps)
		ps.runRangeInPlace(0, h, planes)
		return
	}
	var startsBuf [65]int
	starts := startsBuf[:nw+1]
	if nw > 64 {
		starts = make([]int, nw+1)
	}
	for t := range nw {
		starts[t] = (h * t) / nw
	}
	starts[nw] = h
	seamElem := (nw - 1) * r * w * nCh
	seamBuf := getFilterBuf(seamElem)
	defer putFilterBuf(seamBuf)
	var b1, wg sync.WaitGroup
	b1.Add(nw)
	wg.Add(nw)
	for t := range nw {
		go func(tid int) {
			defer wg.Done()
			y0, y1 := starts[tid], starts[tid+1]
			ps := getFilterPipeState()
			defer putFilterPipeState(ps)
			func() {
				defer b1.Done()
				ps.init(fp, &src, 0, w)
				if tid > 0 {
					base := (tid - 1) * r * w * nCh
					ps.resetForStart(y0)
					for dy := range r {
						var dst [3][]float32
						for c := range nCh {
							off := base + (c*r+dy)*w
							dst[c] = seamBuf.data[off : off+w]
						}
						ps.stepOutputRowInto(y0+dy, dst, 0)
					}
				}
			}()
			b1.Wait()
			if tid == 0 {
				ps.runRangeInPlace(y0, y1, planes)
			} else {
				ps.continueRangeInPlace(y0+r, y1, planes)
			}
		}(t)
	}
	wg.Wait()
	for tid := 1; tid < nw; tid++ {
		y0 := starts[tid]
		base := (tid - 1) * r * w * nCh
		for c := range nCh {
			for dy := range r {
				off := base + (c*r+dy)*w
				copy(planes[c][(y0+dy)*w:(y0+dy+1)*w], seamBuf.data[off:off+w])
			}
		}
	}
}

// runFilterWideTiled 对宽图与宽矮或中宽超高图采用二维分块、固定工作池复用与并行接缝写回执行就地融合滤波
// 入参: fp 融合流水线执行计划, planes 通道浮点平面切片, workers 并发工作Goroutine数量
func runFilterWideTiled(fp *filterPlan, planes [][]float32, workers int) {
	w, h, nCh, r := fp.w, fp.h, fp.nCh, fp.totalR
	numCols := (w + filterTileW - 1) / filterTileW
	if numCols > 1 && w-(numCols-1)*filterTileW < max(8, 2*r+2) {
		numCols--
	}
	colStarts := make([]int, numCols+1)
	for i := range numCols {
		colStarts[i] = i * filterTileW
	}
	colStarts[numCols] = w
	availW := 1
	if workers != 1 && w*h >= 4096 {
		availW = resolveWorkers(workers, max(numCols, h/max(32, 2*r+2)))
	}
	minBandH := max(32, 2*r+2)
	maxBands := 1
	superChunkH := filterChunkH
	if availW > numCols && h >= 2*minBandH {
		wantBands := (availW + numCols - 1) / numCols
		byH := h / minBandH
		maxBands = min(wantBands, byH)
		haloPerBound := 2 * r * w * nCh
		if haloPerBound > 0 {
			byMem := 1 + (384*1024)/haloPerBound
			if maxBands > byMem {
				maxBands = max(1, byMem)
			}
		}
		if maxBands > 1 {
			bandH := min(filterChunkH, max(minBandH, (h+maxBands-1)/maxBands))
			if numCols > 1 {
				seamPerRow := 2 * (numCols - 1) * r * nCh
				maxSuperByMem := (384 * 1024) / max(1, seamPerRow)
				if maxBands*bandH > maxSuperByMem {
					bandH = max(minBandH, maxSuperByMem/maxBands)
				}
			}
			superChunkH = maxBands * bandH
		}
	}
	seamRowStride := r * w
	var prevSeamBuf, nextSeamBuf *float32Buf
	var prevSeam, nextSeam [][]float32
	if h > superChunkH {
		prevSeamBuf = getFilterBuf(nCh * seamRowStride)
		nextSeamBuf = getFilterBuf(nCh * seamRowStride)
		defer putFilterBuf(prevSeamBuf)
		defer putFilterBuf(nextSeamBuf)
		prevSeam = make([][]float32, nCh)
		nextSeam = make([][]float32, nCh)
		for c := range nCh {
			prevSeam[c] = prevSeamBuf.data[c*seamRowStride : (c+1)*seamRowStride]
			nextSeam[c] = nextSeamBuf.data[c*seamRowStride : (c+1)*seamRowStride]
		}
	}
	if availW <= 1 {
		colHalo := getFilterBuf(nCh * r * filterChunkH)
		defer putFilterBuf(colHalo)
		ps := getFilterPipeState()
		defer putFilterPipeState(ps)
		for chunkY0 := 0; chunkY0 < h; chunkY0 += filterChunkH {
			chunkY1 := min(chunkY0+filterChunkH, h)
			chunkH := chunkY1 - chunkY0
			if chunkY1 < h {
				copyRows := min(r, chunkH)
				srcY0 := chunkY1 - copyRows
				for c := range nCh {
					copy(nextSeam[c][:copyRows*w], planes[c][srcY0*w:chunkY1*w])
				}
			}
			src := filterRowSource{planes: planes, w: w, h: h, seam: prevSeam, seamY0: chunkY0 - r, seamRows: r}
			if chunkY0 == 0 {
				src.seam = nil
				src.seamRows = 0
			}
			for ci := range numCols {
				ps.rebind(fp, &src, colStarts[ci], colStarts[ci+1])
				ps.runTileInPlace(chunkY0, chunkY1, planes, ci > 0, colHalo.data, chunkH)
			}
			prevSeam, nextSeam = nextSeam, prevSeam
		}
		return
	}
	var colSeamBuf *float32Buf
	if numCols > 1 {
		colSeamBuf = getFilterBuf(2 * (numCols - 1) * r * min(h, superChunkH) * nCh)
		defer putFilterBuf(colSeamBuf)
	}
	var horizHaloBuf *float32Buf
	var topHalos, botHalos [][][]float32
	if maxBands > 1 {
		horizHaloBuf = getFilterBuf((maxBands - 1) * 2 * nCh * seamRowStride)
		defer putFilterBuf(horizHaloBuf)
		topHalos = make([][][]float32, maxBands-1)
		botHalos = make([][][]float32, maxBands-1)
		pos := 0
		for b := range maxBands - 1 {
			topHalos[b] = make([][]float32, nCh)
			botHalos[b] = make([][]float32, nCh)
			for c := range nCh {
				topHalos[b][c] = horizHaloBuf.data[pos : pos+seamRowStride]
				pos += seamRowStride
			}
			for c := range nCh {
				botHalos[b][c] = horizHaloBuf.data[pos : pos+seamRowStride]
				pos += seamRowStride
			}
		}
	}
	bandStarts := make([]int, maxBands+1)
	bandSrcs := make([]filterRowSource, maxBands)
	bandSeamOff := make([]int, maxBands)
	numSeams := numCols - 1
	for superY0 := 0; superY0 < h; superY0 += superChunkH {
		superY1 := min(superY0+superChunkH, h)
		superH := superY1 - superY0
		if superY1 < h {
			copyRows := min(r, superH)
			srcY0 := superY1 - copyRows
			for c := range nCh {
				copy(nextSeam[c][:copyRows*w], planes[c][srcY0*w:superY1*w])
			}
		}
		nb := min(maxBands, max(1, superH/minBandH))
		for b := range nb {
			bandStarts[b] = superY0 + (superH*b)/nb
		}
		bandStarts[nb] = superY1
		for b := range nb - 1 {
			by := bandStarts[b+1]
			for c := range nCh {
				copy(topHalos[b][c], planes[c][(by-r)*w:by*w])
				copy(botHalos[b][c], planes[c][by*w:(by+r)*w])
			}
		}
		seamCursor := 0
		for b := range nb {
			y0, y1 := bandStarts[b], bandStarts[b+1]
			bandSeamOff[b] = seamCursor
			seamCursor += 2 * numSeams * r * (y1 - y0) * nCh
			s := filterRowSource{planes: planes, w: w, h: h}
			if b == 0 {
				if superY0 > 0 {
					s.seam = prevSeam
					s.seamY0 = superY0 - r
					s.seamRows = r
				}
			} else {
				s.seam = topHalos[b-1]
				s.seamY0 = y0 - r
				s.seamRows = r
			}
			if b < nb-1 {
				s.botSeam = botHalos[b]
				s.botSeamY0 = y1
				s.botSeamRows = r
			}
			bandSrcs[b] = s
		}
		totalTiles := nb * numCols
		totalSeams := nb * numSeams
		nw := min(availW, totalTiles)
		var nextTile atomic.Int64
		var nextSeamIdx atomic.Int64
		var b1, wg sync.WaitGroup
		b1.Add(nw)
		wg.Add(nw - 1)
		workerRun := func() {
			ps := getFilterPipeState()
			defer putFilterPipeState(ps)
			func() {
				defer b1.Done()
				for {
					idx := int(nextTile.Add(1) - 1)
					if idx >= totalTiles {
						return
					}
					b := idx / numCols
					ci := idx % numCols
					y0, y1 := bandStarts[b], bandStarts[b+1]
					bh := y1 - y0
					ps.rebind(fp, &bandSrcs[b], colStarts[ci], colStarts[ci+1])
					var leftSlice, rightSlice []float32
					if numSeams > 0 {
						seamStride := r * bh * nCh
						base := bandSeamOff[b]
						if ci > 0 {
							off := base + (2*(ci-1)+1)*seamStride
							leftSlice = colSeamBuf.data[off : off+seamStride]
						}
						if ci < numCols-1 {
							off := base + (2*ci)*seamStride
							rightSlice = colSeamBuf.data[off : off+seamStride]
						}
					}
					ps.runTileDeferredEdges(y0, y1, planes, leftSlice, rightSlice, bh)
				}
			}()
			b1.Wait()
			if totalSeams == 0 {
				return
			}
			for {
				sIdx := int(nextSeamIdx.Add(1) - 1)
				if sIdx >= totalSeams {
					return
				}
				b := sIdx / numSeams
				ci := sIdx % numSeams
				y0, y1 := bandStarts[b], bandStarts[b+1]
				bh := y1 - y0
				bx := colStarts[ci+1]
				seamStride := r * bh * nCh
				base := bandSeamOff[b]
				rOff := base + (2*ci)*seamStride
				lOff := base + (2*ci+1)*seamStride
				for c := range nCh {
					for dy := range bh {
						rowBase := (y0 + dy) * w
						srcR := rOff + (c*bh+dy)*r
						srcL := lOff + (c*bh+dy)*r
						copy(planes[c][rowBase+bx-r:rowBase+bx], colSeamBuf.data[srcR:srcR+r])
						copy(planes[c][rowBase+bx:rowBase+bx+r], colSeamBuf.data[srcL:srcL+r])
					}
				}
			}
		}
		for range nw - 1 {
			go func() {
				defer wg.Done()
				workerRun()
			}()
		}
		workerRun()
		wg.Wait()
		prevSeam, nextSeam = nextSeam, prevSeam
	}
}

// readSourceRow 读取指定物理行号的源像素切片，优先命中上下边界原图快照避免读取已覆写行
// 入参: c 通道索引, y 物理行号（0至h-1）
// 返回: []float32 对应通道整行切片
func (src *filterRowSource) readSourceRow(c, y int) []float32 {
	if src.seam != nil && y >= src.seamY0 && y < src.seamY0+src.seamRows {
		off := (y - src.seamY0) * src.w
		return src.seam[c][off : off+src.w]
	}
	if src.botSeam != nil && y >= src.botSeamY0 && y < src.botSeamY0+src.botSeamRows {
		off := (y - src.botSeamY0) * src.w
		return src.botSeam[c][off : off+src.w]
	}
	off := y * src.w
	return src.planes[c][off : off+src.w]
}

// init 按指定列区间与执行计划分配并切分环形行缓冲工作区
// 入参: fp 融合流水线执行计划, src 源行读取视图, x0 输出起始列, x1 输出结束列
func (ps *filterPipeState) init(fp *filterPlan, src *filterRowSource, x0, x1 int) {
	ps.plan = fp
	ps.src = src
	ps.x0 = x0
	ps.x1 = x1
	ps.baseX = x0 - fp.totalR
	ps.bufSpan = (x1 - x0) + 2*fp.totalR
	ps.stride = ((ps.bufSpan + 2*filterRowPad) + 7) &^ 7
	nCh := fp.nCh
	rowsNeeded := nCh * 8
	if fp.doGab && fp.doEPF {
		rowsNeeded += nCh * 8
	}
	if fp.doE0 {
		rowsNeeded += nCh * 8
	}
	if fp.doE1 && fp.doE2 {
		rowsNeeded += nCh * 4
	}
	if fp.doE1 {
		rowsNeeded += 4 + 8 + 1
	}
	if fp.delay > 0 {
		rowsNeeded += nCh * 4
	} else {
		rowsNeeded += nCh
	}
	rowsNeeded++
	ps.inBuf = getFilterBuf(rowsNeeded * ps.stride)
	data := ps.inBuf.data
	pos := 0
	nextRow := func() []float32 {
		s := data[pos : pos+ps.stride]
		pos += ps.stride
		return s
	}
	for c := range nCh {
		for i := range 8 {
			ps.inRing[c][i] = nextRow()
		}
	}
	if fp.doGab && fp.doEPF {
		for c := range nCh {
			for i := range 8 {
				ps.gabRing[c][i] = nextRow()
			}
		}
	}
	if fp.doE0 {
		for c := range nCh {
			for i := range 8 {
				ps.e0Ring[c][i] = nextRow()
			}
		}
	}
	if fp.doE1 && fp.doE2 {
		for c := range nCh {
			for i := range 4 {
				ps.e1Ring[c][i] = nextRow()
			}
		}
	}
	if fp.doE1 {
		for i := range 4 {
			ps.hRing[i] = nextRow()
		}
		for i := range 8 {
			ps.vRing[i] = nextRow()
		}
		ps.zeroRow = nextRow()
		clear(ps.zeroRow)
	}
	if fp.delay > 0 {
		for c := range nCh {
			for i := range 4 {
				ps.delayRing[c][i] = nextRow()
			}
		}
	} else {
		for c := range nCh {
			ps.outRow[c] = nextRow()
		}
	}
	ps.invBuf = nextRow()
	ps.gX0 = max(0, x0-fp.rAfterGab)
	ps.gX1 = min(fp.w, x1+fp.rAfterGab)
	ps.e0X0 = max(0, x0-fp.rAfterE0)
	ps.e0X1 = min(fp.w, x1+fp.rAfterE0)
	ps.e1X0 = max(0, x0-fp.rAfterE1)
	ps.e1X1 = min(fp.w, x1+fp.rAfterE1)
	ps.hvX0 = ps.e1X0 - 1
	ps.hvX1 = ps.e1X1 + 2
	ps.resetForStart(0)
}

// rebind 在底层环形缓冲尺寸兼容时免分配复用并重绑列区间，否则重新初始化工作区
// 入参: fp 融合流水线执行计划, src 源行读取视图, x0 输出起始列, x1 输出结束列
func (ps *filterPipeState) rebind(fp *filterPlan, src *filterRowSource, x0, x1 int) {
	span := (x1 - x0) + 2*fp.totalR
	if ps.inBuf == nil || ps.plan != fp || ps.bufSpan != span {
		ps.release()
		ps.init(fp, src, x0, x1)
		return
	}
	ps.src = src
	ps.x0 = x0
	ps.x1 = x1
	ps.baseX = x0 - fp.totalR
	ps.gX0 = max(0, x0-fp.rAfterGab)
	ps.gX1 = min(fp.w, x1+fp.rAfterGab)
	ps.e0X0 = max(0, x0-fp.rAfterE0)
	ps.e0X1 = min(fp.w, x1+fp.rAfterE0)
	ps.e1X0 = max(0, x0-fp.rAfterE1)
	ps.e1X1 = min(fp.w, x1+fp.rAfterE1)
	ps.hvX0 = ps.e1X0 - 1
	ps.hvX1 = ps.e1X1 + 2
	ps.resetForStart(0)
}

// release 将工作区底层环形行缓冲归还对象池
func (ps *filterPipeState) release() {
	putFilterBuf(ps.inBuf)
	ps.inBuf = nil
}

// resetForStart 重置各阶段已计算行游标以从指定起始输出行yStart启动流水线
// 入参: yStart 起始输出行号
func (ps *filterPipeState) resetForStart(yStart int) {
	fp := ps.plan
	inStart := max(0, yStart-fp.totalR)
	ps.inLoaded = inStart - 1
	ps.gabDone = max(0, yStart-fp.rAfterGab) - 1
	ps.e0Done = max(0, yStart-fp.rAfterE0) - 1
	ps.hvDone = max(0, yStart-fp.rAfterE1-2) - 1
	ps.e1Done = max(0, yStart-fp.rAfterE1) - 1
}

// fillRowMirrors 对缓冲区中位于图像左右边缘的有效行补充4像素镜像填充
// 入参: row 行缓冲切片, cx0 有效起始列, cx1 有效结束列
func (ps *filterPipeState) fillRowMirrors(row []float32, cx0, cx1 int) {
	w := ps.plan.w
	offBase := filterRowPad - ps.baseX
	if cx0 == 0 {
		for k := 1; k <= 4; k++ {
			row[offBase-k] = row[offBase+mirrorCoord(-k, w)]
		}
	}
	if cx1 == w {
		for k := range 4 {
			row[offBase+w+k] = row[offBase+mirrorCoord(w+k, w)]
		}
	}
}

// loadInputRow 加载单个物理源行至输入环形缓冲并补齐左右镜像边界
// 入参: y 物理行号（0至h-1）
func (ps *filterPipeState) loadInputRow(y int) {
	fp := ps.plan
	w := fp.w
	slot := y & 7
	offBase := filterRowPad - ps.baseX
	cx0 := max(0, ps.baseX)
	cx1 := min(w, ps.baseX+ps.bufSpan)
	for c := range fp.nCh {
		srcRow := ps.src.readSourceRow(c, y)
		dst := ps.inRing[c][slot]
		copy(dst[offBase+cx0:offBase+cx1], srcRow[cx0:cx1])
		if ps.baseX < 0 {
			for x := ps.baseX; x < 0; x++ {
				dst[offBase+x] = srcRow[mirrorCoord(x, w)]
			}
		}
		if ps.baseX+ps.bufSpan > w {
			for x := w; x < ps.baseX+ps.bufSpan; x++ {
				dst[offBase+x] = srcRow[mirrorCoord(x, w)]
			}
		}
	}
}

// ensureInput 确保物理行[0..targetY]已加载入输入环形缓冲
// 入参: targetY 需要就绪的最大物理行号
func (ps *filterPipeState) ensureInput(targetY int) {
	if targetY >= ps.plan.h {
		targetY = ps.plan.h - 1
	}
	for ps.inLoaded < targetY {
		ps.inLoaded++
		ps.loadInputRow(ps.inLoaded)
	}
}

// computeGaborishRow 计算指定行的Gaborish滤波结果写入目标缓冲并按需补齐边界镜像
// 入参: y 物理行号, dst 目标通道行缓冲数组, dstOff 目标写入起始偏移, x0 计算起始列, x1 计算结束列, mirror 是否补齐左右镜像
func (ps *filterPipeState) computeGaborishRow(y int, dst [3][]float32, dstOff, x0, x1 int, mirror bool) {
	fp := ps.plan
	ps.ensureInput(y + 1)
	yM := mirrorCoord(y-1, fp.h) & 7
	y0 := y & 7
	yP := mirrorCoord(y+1, fp.h) & 7
	idx0 := filterRowPad + (x0 - ps.baseX)
	n := x1 - x0
	for c := range fp.nCh {
		if !fp.gabActive[c] {
			copy(dst[c][dstOff:dstOff+n], ps.inRing[c][y0][idx0:idx0+n])
		} else {
			args := gaborishRowArgs{
				rM:  &ps.inRing[c][yM][idx0],
				r0:  &ps.inRing[c][y0][idx0],
				rP:  &ps.inRing[c][yP][idx0],
				dst: &dst[c][dstOff],
				n:   int64(n),
				wc:  fp.wc[c],
				wa:  fp.wa[c],
				wd:  fp.wd[c],
			}
			gaborishRowSIMD(&args)
		}
		if mirror {
			ps.fillRowMirrors(dst[c], x0, x1)
		}
	}
}

// ensureGaborish 确保Gaborish阶段已产出至物理行targetY
// 入参: targetY 需要就绪的最大物理行号
func (ps *filterPipeState) ensureGaborish(targetY int) {
	if targetY >= ps.plan.h {
		targetY = ps.plan.h - 1
	}
	idx0 := filterRowPad + (ps.gX0 - ps.baseX)
	for ps.gabDone < targetY {
		ps.gabDone++
		y := ps.gabDone
		slot := y & 7
		var dst [3][]float32
		for c := range ps.plan.nCh {
			dst[c] = ps.gabRing[c][slot]
		}
		ps.computeGaborishRow(y, dst, idx0, ps.gX0, ps.gX1, true)
	}
}

// getPreE0Row 返回喂给EPF Step0或Step1的前级行缓冲引用
// 入参: c 通道索引, y 逻辑行号
// 返回: []float32 对应通道已镜像填充的前级行切片
func (ps *filterPipeState) getPreE0Row(c, y int) []float32 {
	slot := mirrorCoord(y, ps.plan.h) & 7
	if ps.plan.doGab {
		return ps.gabRing[c][slot]
	}
	return ps.inRing[c][slot]
}

// ensurePreE0 确保EPF Step0前级（输入或Gaborish）已就绪至物理行targetY
// 入参: targetY 需要就绪的最大物理行号
func (ps *filterPipeState) ensurePreE0(targetY int) {
	if ps.plan.doGab {
		ps.ensureGaborish(targetY)
		return
	}
	ps.ensureInput(targetY)
}

// fillInvSigmaRow 填充单行[x0,x1)各像素的EPF逆滤波强度数组，sigma<0.3处写入+Inf
// 入参: y 物理行号, step EPF步编号（0至2）, x0 起始列, x1 结束列, scale1Ch 单通道时乘以sSum否则1.0
func (ps *filterPipeState) fillInvSigmaRow(y, step, x0, x1 int, scale1Ch float32) {
	fp := ps.plan
	sm := fp.stepSM[step] * scale1Ch
	borderMul := fp.borderMul
	yBorder := (y&7) == 0 || (y&7) == 7
	inv := ps.invBuf[:x1-x0]
	if !fp.isVarDCT {
		baseInv := sm / fp.modSigma
		borderInv := baseInv * borderMul
		if yBorder {
			for i := range inv {
				inv[i] = borderInv
			}
			return
		}
		for i := range inv {
			x := x0 + i
			if (x&7) == 0 || (x&7) == 7 {
				inv[i] = borderInv
			} else {
				inv[i] = baseInv
			}
		}
		return
	}
	sigmaRow := (y >> 3) * fp.sigmaW
	sigmaMap := fp.sigmaMap
	for x := x0; x < x1; {
		bx := x >> 3
		segEnd := min((bx+1)<<3, x1)
		sigma := sigmaMap[sigmaRow+bx]
		if !(sigma >= 0.3) {
			for ; x < segEnd; x++ {
				inv[x-x0] = epfSkipInvF32
			}
			continue
		}
		baseInv := sm / sigma
		borderInv := baseInv * borderMul
		if yBorder {
			for ; x < segEnd; x++ {
				inv[x-x0] = borderInv
			}
		} else {
			for ; x < segEnd; x++ {
				if (x&7) == 0 || (x&7) == 7 {
					inv[x-x0] = borderInv
				} else {
					inv[x-x0] = baseInv
				}
			}
		}
	}
}

// computeE0Row 计算指定行的EPF Step0滤波结果并按需补齐边界镜像
// 入参: y 物理行号, dst 目标通道行缓冲数组, dstOff 目标写入起始偏移, x0 计算起始列, x1 计算结束列, mirror 是否补齐左右镜像
func (ps *filterPipeState) computeE0Row(y int, dst [3][]float32, dstOff, x0, x1 int, mirror bool) {
	fp := ps.plan
	ps.ensurePreE0(y + 3)
	idx0 := filterRowPad + (x0 - ps.baseX)
	n := x1 - x0
	if fp.nCh == 3 {
		ps.fillInvSigmaRow(y, 0, x0, x1, 1.0)
		var args epfStep0Row3ChArgs
		for k := range 7 {
			yy := y - 3 + k
			args.p0[k] = &ps.getPreE0Row(0, yy)[idx0]
			args.p1[k] = &ps.getPreE0Row(1, yy)[idx0]
			args.p2[k] = &ps.getPreE0Row(2, yy)[idx0]
		}
		args.inv = &ps.invBuf[0]
		args.o0 = &dst[0][dstOff]
		args.o1 = &dst[1][dstOff]
		args.o2 = &dst[2][dstOff]
		args.offsets = &epfStep0NeighborOffsets
		args.n = int64(n)
		args.s0 = fp.s0
		args.s1 = fp.s1
		args.s2 = fp.s2
		epfStep0Row3ChSIMD(&args)
	} else {
		ps.fillInvSigmaRow(y, 0, x0, x1, fp.sSum)
		var args epfStep0Row1ChArgs
		for k := range 7 {
			args.p[k] = &ps.getPreE0Row(0, y-3+k)[idx0]
		}
		args.inv = &ps.invBuf[0]
		args.o = &dst[0][dstOff]
		args.offsets = &epfStep0NeighborOffsets
		args.n = int64(n)
		epfStep0Row1ChSIMD(&args)
	}
	if mirror {
		for c := range fp.nCh {
			ps.fillRowMirrors(dst[c], x0, x1)
		}
	}
}

// ensureE0 确保EPF Step0已产出至物理行targetY
// 入参: targetY 需要就绪的最大物理行号
func (ps *filterPipeState) ensureE0(targetY int) {
	if targetY >= ps.plan.h {
		targetY = ps.plan.h - 1
	}
	idx0 := filterRowPad + (ps.e0X0 - ps.baseX)
	for ps.e0Done < targetY {
		ps.e0Done++
		y := ps.e0Done
		slot := y & 7
		var dst [3][]float32
		for c := range ps.plan.nCh {
			dst[c] = ps.e0Ring[c][slot]
		}
		ps.computeE0Row(y, dst, idx0, ps.e0X0, ps.e0X1, true)
	}
}

// getPreE1Row 返回喂给EPF Step1的前级行缓冲引用
// 入参: c 通道索引, y 逻辑行号
// 返回: []float32 对应通道已镜像填充的前级行切片
func (ps *filterPipeState) getPreE1Row(c, y int) []float32 {
	slot := mirrorCoord(y, ps.plan.h) & 7
	if ps.plan.doE0 {
		return ps.e0Ring[c][slot]
	}
	if ps.plan.doGab {
		return ps.gabRing[c][slot]
	}
	return ps.inRing[c][slot]
}

// ensurePreE1 确保EPF Step1前级（输入、Gaborish或Step0）已就绪至物理行targetY
// 入参: targetY 需要就绪的最大物理行号
func (ps *filterPipeState) ensurePreE1(targetY int) {
	if ps.plan.doE0 {
		ps.ensureE0(targetY)
		return
	}
	if ps.plan.doGab {
		ps.ensureGaborish(targetY)
		return
	}
	ps.ensureInput(targetY)
}

// ensureHV 确保EPF Step1使用的水平与垂直相邻加权SAD行已就绪至物理行targetY
// 入参: targetY 需要就绪的最大物理行号
func (ps *filterPipeState) ensureHV(targetY int) {
	fp := ps.plan
	if targetY >= fp.h {
		targetY = fp.h - 1
	}
	if ps.hvDone >= targetY {
		return
	}
	ps.ensurePreE1(targetY)
	idx0 := filterRowPad + (ps.hvX0 - ps.baseX)
	n := ps.hvX1 - ps.hvX0
	for ps.hvDone < targetY {
		ps.hvDone++
		y := ps.hvDone
		hDst := ps.hRing[y&3]
		var vDst []float32
		if y > 0 {
			vDst = ps.vRing[y&7]
		}
		if fp.nCh == 3 {
			args := epfSADHVArgs{
				p0C: &ps.getPreE1Row(0, y)[idx0],
				p1C: &ps.getPreE1Row(1, y)[idx0],
				p2C: &ps.getPreE1Row(2, y)[idx0],
				h:   &hDst[idx0],
				n:   int64(n),
				s0:  fp.s0,
				s1:  fp.s1,
				s2:  fp.s2,
			}
			if y > 0 {
				args.p0M = &ps.getPreE1Row(0, y-1)[idx0]
				args.p1M = &ps.getPreE1Row(1, y-1)[idx0]
				args.p2M = &ps.getPreE1Row(2, y-1)[idx0]
				args.v = &vDst[idx0]
			}
			epfSADHorizVert3ChSIMD(&args)
		} else {
			args := epfSADHV1ChArgs{
				pC:   &ps.getPreE1Row(0, y)[idx0],
				h:    &hDst[idx0],
				n:    int64(n),
				sSum: fp.sSum,
			}
			if y > 0 {
				args.pM = &ps.getPreE1Row(0, y-1)[idx0]
				args.v = &vDst[idx0]
			}
			epfSADHorizVert1ChSIMD(&args)
		}
	}
}

// getVRow 根据逻辑行号与图像高度镜像映射返回对应的垂直相邻加权SAD行切片
// 入参: y 逻辑行号
// 返回: []float32 对应垂直加权SAD行切片
func (ps *filterPipeState) getVRow(y int) []float32 {
	a := mirrorCoord(y, ps.plan.h)
	b := mirrorCoord(y-1, ps.plan.h)
	if a == b {
		return ps.zeroRow
	}
	if a > b {
		return ps.vRing[a&7]
	}
	return ps.vRing[b&7]
}

// computeE1Row 计算指定行的EPF Step1滤波结果并按需补齐边界镜像
// 入参: y 物理行号, dst 目标通道行缓冲数组, dstOff 目标写入起始偏移, x0 计算起始列, x1 计算结束列, mirror 是否补齐左右镜像
func (ps *filterPipeState) computeE1Row(y int, dst [3][]float32, dstOff, x0, x1 int, mirror bool) {
	fp := ps.plan
	ps.ensureHV(y + 2)
	idx0 := filterRowPad + (x0 - ps.baseX)
	n := x1 - x0
	hM := ps.hRing[mirrorCoord(y-1, fp.h)&3]
	hC := ps.hRing[y&3]
	hP := ps.hRing[mirrorCoord(y+1, fp.h)&3]
	vM := ps.getVRow(y - 1)
	vC := ps.getVRow(y)
	vP1 := ps.getVRow(y + 1)
	vP2 := ps.getVRow(y + 2)
	ps.fillInvSigmaRow(y, 1, x0, x1, 1.0)
	if fp.nCh == 3 {
		args := epfStep1Row3ChArgs{
			p0M: &ps.getPreE1Row(0, y-1)[idx0],
			p0C: &ps.getPreE1Row(0, y)[idx0],
			p0P: &ps.getPreE1Row(0, y+1)[idx0],
			p1M: &ps.getPreE1Row(1, y-1)[idx0],
			p1C: &ps.getPreE1Row(1, y)[idx0],
			p1P: &ps.getPreE1Row(1, y+1)[idx0],
			p2M: &ps.getPreE1Row(2, y-1)[idx0],
			p2C: &ps.getPreE1Row(2, y)[idx0],
			p2P: &ps.getPreE1Row(2, y+1)[idx0],
			hM:  &hM[idx0],
			hC:  &hC[idx0],
			hP:  &hP[idx0],
			vM:  &vM[idx0],
			vC:  &vC[idx0],
			vP1: &vP1[idx0],
			vP2: &vP2[idx0],
			inv: &ps.invBuf[0],
			o0:  &dst[0][dstOff],
			o1:  &dst[1][dstOff],
			o2:  &dst[2][dstOff],
			n:   int64(n),
		}
		epfStep1Row3ChSIMD(&args)
	} else {
		args := epfStep1Row1ChArgs{
			pM:  &ps.getPreE1Row(0, y-1)[idx0],
			pC:  &ps.getPreE1Row(0, y)[idx0],
			pP:  &ps.getPreE1Row(0, y+1)[idx0],
			hM:  &hM[idx0],
			hC:  &hC[idx0],
			hP:  &hP[idx0],
			vM:  &vM[idx0],
			vC:  &vC[idx0],
			vP1: &vP1[idx0],
			vP2: &vP2[idx0],
			inv: &ps.invBuf[0],
			o:   &dst[0][dstOff],
			n:   int64(n),
		}
		epfStep1Row1ChSIMD(&args)
	}
	if mirror {
		for c := range fp.nCh {
			ps.fillRowMirrors(dst[c], x0, x1)
		}
	}
}

// ensureE1 确保EPF Step1已产出至物理行targetY
// 入参: targetY 需要就绪的最大物理行号
func (ps *filterPipeState) ensureE1(targetY int) {
	if targetY >= ps.plan.h {
		targetY = ps.plan.h - 1
	}
	idx0 := filterRowPad + (ps.e1X0 - ps.baseX)
	for ps.e1Done < targetY {
		ps.e1Done++
		y := ps.e1Done
		slot := y & 3
		var dst [3][]float32
		for c := range ps.plan.nCh {
			dst[c] = ps.e1Ring[c][slot]
		}
		ps.computeE1Row(y, dst, idx0, ps.e1X0, ps.e1X1, true)
	}
}

// computeE2Row 计算指定行的EPF Step2滤波结果写入目标缓冲
// 入参: y 物理行号, dst 目标通道行缓冲数组, dstOff 目标写入起始偏移, x0 计算起始列, x1 计算结束列
func (ps *filterPipeState) computeE2Row(y int, dst [3][]float32, dstOff, x0, x1 int) {
	fp := ps.plan
	ps.ensureE1(y + 1)
	idx0 := filterRowPad + (x0 - ps.baseX)
	n := x1 - x0
	yM := mirrorCoord(y-1, fp.h) & 3
	y0 := y & 3
	yP := mirrorCoord(y+1, fp.h) & 3
	if fp.nCh == 3 {
		ps.fillInvSigmaRow(y, 2, x0, x1, 1.0)
		args := epfStep2Row3ChArgs{
			p0M: &ps.e1Ring[0][yM][idx0],
			p0C: &ps.e1Ring[0][y0][idx0],
			p0P: &ps.e1Ring[0][yP][idx0],
			p1M: &ps.e1Ring[1][yM][idx0],
			p1C: &ps.e1Ring[1][y0][idx0],
			p1P: &ps.e1Ring[1][yP][idx0],
			p2M: &ps.e1Ring[2][yM][idx0],
			p2C: &ps.e1Ring[2][y0][idx0],
			p2P: &ps.e1Ring[2][yP][idx0],
			inv: &ps.invBuf[0],
			o0:  &dst[0][dstOff],
			o1:  &dst[1][dstOff],
			o2:  &dst[2][dstOff],
			n:   int64(n),
			s0:  fp.s0,
			s1:  fp.s1,
			s2:  fp.s2,
		}
		epfStep2Row3ChSIMD(&args)
	} else {
		ps.fillInvSigmaRow(y, 2, x0, x1, fp.sSum)
		args := epfStep2Row1ChArgs{
			pM:  &ps.e1Ring[0][yM][idx0],
			pC:  &ps.e1Ring[0][y0][idx0],
			pP:  &ps.e1Ring[0][yP][idx0],
			inv: &ps.invBuf[0],
			o:   &dst[0][dstOff],
			n:   int64(n),
		}
		epfStep2Row1ChSIMD(&args)
	}
}

// stepOutputRowInto 推进融合流水线将指定物理行y的最终滤波结果直接写入目标行缓冲切片
// 入参: y 目标输出物理行号, dst 目标行缓冲数组, dstOff 目标写入起始偏移
func (ps *filterPipeState) stepOutputRowInto(y int, dst [3][]float32, dstOff int) {
	fp := ps.plan
	if fp.doE2 {
		ps.computeE2Row(y, dst, dstOff, ps.x0, ps.x1)
	} else if fp.doE1 {
		ps.computeE1Row(y, dst, dstOff, ps.x0, ps.x1, false)
	} else {
		ps.computeGaborishRow(y, dst, dstOff, ps.x0, ps.x1, false)
	}
}

// stepOutputRow 推进融合流水线产出指定物理行y的最终滤波输出行缓冲（结果位于索引[0..tw)）
// 入参: y 目标输出物理行号
// 返回: [3][]float32 包含最终输出像素的行缓冲切片
func (ps *filterPipeState) stepOutputRow(y int) [3][]float32 {
	fp := ps.plan
	var dst [3][]float32
	if fp.delay > 0 {
		slot := y & 3
		for c := range fp.nCh {
			dst[c] = ps.delayRing[c][slot]
		}
	} else {
		for c := range fp.nCh {
			dst[c] = ps.outRow[c]
		}
	}
	ps.stepOutputRowInto(y, dst, 0)
	return dst
}

// runRangeInPlace 从头启动流水线处理行区间[y0,y1)并安全就地写回目标平面
// 入参: y0 起始输出行号, y1 结束输出行号, planes 目标输出通道平面
func (ps *filterPipeState) runRangeInPlace(y0, y1 int, planes [][]float32) {
	ps.resetForStart(y0)
	ps.continueRangeInPlace(y0, y1, planes)
}

// continueRangeInPlace 沿当前流水线游标继续处理[y0,y1)并按需延迟写回以零冲突覆写目标平面
// 入参: y0 起始输出行号, y1 结束输出行号, planes 目标输出通道平面
func (ps *filterPipeState) continueRangeInPlace(y0, y1 int, planes [][]float32) {
	fp := ps.plan
	nCh, w, delay := fp.nCh, fp.w, fp.delay
	tw := ps.x1 - ps.x0
	if delay == 0 {
		for y := y0; y < y1; y++ {
			var dst [3][]float32
			rowOff := y*w + ps.x0
			for c := range nCh {
				dst[c] = planes[c][rowOff : rowOff+tw]
			}
			ps.stepOutputRowInto(y, dst, 0)
		}
		return
	}
	for y := y0; y < y1; y++ {
		ps.stepOutputRow(y)
		if wy := y - delay; wy >= y0 {
			wSlot := wy & 3
			rowOff := wy*w + ps.x0
			for c := range nCh {
				copy(planes[c][rowOff:rowOff+tw], ps.delayRing[c][wSlot][:tw])
			}
		}
	}
	for wy := max(y0, y1-delay); wy < y1; wy++ {
		wSlot := wy & 3
		rowOff := wy*w + ps.x0
		for c := range nCh {
			copy(planes[c][rowOff:rowOff+tw], ps.delayRing[c][wSlot][:tw])
		}
	}
}

// runTileInPlace 在单线程宽图列块扫描中就地写回右侧非冲突区域并交替保护列间右边缘Halo
// 入参: y0 起始输出行号, y1 结束输出行号, planes 目标输出通道平面, hasPrev 是否需先回写上一列暂存边缘, haloBuf 列间暂存缓冲, chunkH 当前水平大带高度
func (ps *filterPipeState) runTileInPlace(y0, y1 int, planes [][]float32, hasPrev bool, haloBuf []float32, chunkH int) {
	fp := ps.plan
	nCh, w, r, delay := fp.nCh, fp.w, fp.totalR, fp.delay
	tw := ps.x1 - ps.x0
	hasNext := ps.x1 < w
	var nextHalo []float32
	if hasNext {
		nextHaloBuf := getFilterBuf(nCh * r * chunkH)
		defer putFilterBuf(nextHaloBuf)
		nextHalo = nextHaloBuf.data
	}
	ps.resetForStart(y0)
	writeRow := func(wy int, rows [3][]float32) {
		dy := wy - y0
		rowOff := wy*w + ps.x0
		writeEnd := tw
		if hasNext {
			writeEnd = tw - r
			for c := range nCh {
				hOff := (c*chunkH + dy) * r
				copy(nextHalo[hOff:hOff+r], rows[c][writeEnd:tw])
			}
		}
		for c := range nCh {
			copy(planes[c][rowOff:rowOff+writeEnd], rows[c][:writeEnd])
		}
	}
	if delay == 0 {
		for y := y0; y < y1; y++ {
			rows := ps.stepOutputRow(y)
			writeRow(y, rows)
		}
	} else {
		for y := y0; y < y1; y++ {
			ps.stepOutputRow(y)
			if wy := y - delay; wy >= y0 {
				wSlot := wy & 3
				var rows [3][]float32
				for c := range nCh {
					rows[c] = ps.delayRing[c][wSlot]
				}
				writeRow(wy, rows)
			}
		}
		for wy := max(y0, y1-delay); wy < y1; wy++ {
			wSlot := wy & 3
			var rows [3][]float32
			for c := range nCh {
				rows[c] = ps.delayRing[c][wSlot]
			}
			writeRow(wy, rows)
		}
	}
	if hasPrev {
		px := ps.x0 - r
		for c := range nCh {
			for dy := range chunkH {
				hOff := (c*chunkH + dy) * r
				copy(planes[c][(y0+dy)*w+px:(y0+dy)*w+ps.x0], haloBuf[hOff:hOff+r])
			}
		}
	}
	if hasNext {
		copy(haloBuf[:nCh*r*chunkH], nextHalo[:nCh*r*chunkH])
	}
}

// runTileDeferredEdges 在并发宽图列块扫描中将左右接缝边缘各r列暂存至独立缓冲并直接就地写回中间安全列区间
// 入参: y0 起始输出行号, y1 结束输出行号, planes 目标输出通道平面, leftOut 左接缝暂存切片（首列为nil）, rightOut 右接缝暂存切片（末列为nil）, chunkH 当前水平大带高度
func (ps *filterPipeState) runTileDeferredEdges(y0, y1 int, planes [][]float32, leftOut, rightOut []float32, chunkH int) {
	fp := ps.plan
	nCh, w, r, delay := fp.nCh, fp.w, fp.totalR, fp.delay
	tw := ps.x1 - ps.x0
	midStart := 0
	if leftOut != nil {
		midStart = r
	}
	midEnd := tw
	if rightOut != nil {
		midEnd = tw - r
	}
	ps.resetForStart(y0)
	writeRow := func(wy int, rows [3][]float32) {
		dy := wy - y0
		rowOff := wy*w + ps.x0
		for c := range nCh {
			if leftOut != nil {
				lOff := (c*chunkH + dy) * r
				copy(leftOut[lOff:lOff+r], rows[c][:r])
			}
			if midEnd > midStart {
				copy(planes[c][rowOff+midStart:rowOff+midEnd], rows[c][midStart:midEnd])
			}
			if rightOut != nil {
				rOff := (c*chunkH + dy) * r
				copy(rightOut[rOff:rOff+r], rows[c][tw-r:tw])
			}
		}
	}
	if delay == 0 {
		for y := y0; y < y1; y++ {
			rows := ps.stepOutputRow(y)
			writeRow(y, rows)
		}
		return
	}
	for y := y0; y < y1; y++ {
		ps.stepOutputRow(y)
		if wy := y - delay; wy >= y0 {
			wSlot := wy & 3
			var rows [3][]float32
			for c := range nCh {
				rows[c] = ps.delayRing[c][wSlot]
			}
			writeRow(wy, rows)
		}
	}
	for wy := max(y0, y1-delay); wy < y1; wy++ {
		wSlot := wy & 3
		var rows [3][]float32
		for c := range nCh {
			rows[c] = ps.delayRing[c][wSlot]
		}
		writeRow(wy, rows)
	}
}
