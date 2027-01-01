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
	"fmt"
	"runtime"
	"runtime/debug"
	"sync"
	"sync/atomic"
	"time"
)

// jxlWorkerIdleTimeout 控制惰性持久化工作池中空闲工作Goroutine的自动回收时长
const jxlWorkerIdleTimeout = 15 * time.Millisecond

// jxlGlobalWorkerPool、jxlBatchPool与jxlSlotBatchPool提供全包共享的惰性持久化工作池及批次对象池
var (
	jxlGlobalWorkerPool jxlWorkerPool
	jxlBatchPool        = sync.Pool{
		New: func() any {
			return &jxlWorkerBatch{}
		},
	}
	jxlSlotBatchPool = sync.Pool{
		New: func() any {
			return &jxlSlotBatch{}
		},
	}
)

// workerPanicError 封装工作Goroutine捕获的panic值及其原始调用栈
type workerPanicError struct {
	value any
	stack []byte
}

// jxlWorkerPool 管理可按需扩容并在空闲后自动退出的持久化工作Goroutine池
type jxlWorkerPool struct {
	mu   sync.Mutex
	idle []*jxlPoolWorker
}

// jxlPoolWorker 表示单个可复用的持久化工作Goroutine及其单槽任务通道
type jxlPoolWorker struct {
	ch      chan jxlWorkerTask
	idleIdx int
}

// jxlWorkerTask 描述派发给单个持久化工作Goroutine的有上下文批次或纯槽位批次
type jxlWorkerTask struct {
	batch     *jxlWorkerBatch
	slotBatch *jxlSlotBatch
	slot      int
}

// jxlRunCtx 为单批次并发执行提供零分配快速错误检测及按需惰性构建的取消上下文
type jxlRunCtx struct {
	parent        context.Context
	parentErr     error
	state         atomic.Int32
	mu            sync.Mutex
	done          chan struct{}
	stopParent    func() bool
	afterFuncUsed bool
}

// jxlWorkerBatch 承载单次带Context与错误仲裁的并发任务批次状态
type jxlWorkerBatch struct {
	runCtx     jxlRunCtx
	tasks      int
	fn         func(context.Context, int) error
	next       atomic.Int64
	mu         sync.Mutex
	firstErr   error
	panicVal   any
	panicStack []byte
	hasPanic   bool
	wg         sync.WaitGroup
}

// jxlSlotBatch 承载单次无错误纯槽位数据并行的任务批次状态
type jxlSlotBatch struct {
	fn         func(int)
	mu         sync.Mutex
	panicVal   any
	panicStack []byte
	hasPanic   bool
	wg         sync.WaitGroup
}

// execJXLWorkerTask 执行单次派发给持久化工作Goroutine的任务并通知对应WaitGroup完成
// 入参: task 待执行的批次任务
func execJXLWorkerTask(task jxlWorkerTask) {
	if task.batch != nil {
		task.batch.runLoop()
		task.batch.wg.Done()
		return
	}
	task.slotBatch.runOne(task.slot)
	task.slotBatch.wg.Done()
}

// normalizeWorkers 规范化并发工作Goroutine数量，非正值时回退为GOMAXPROCS
// 入参: requested 请求的并发数
// 返回: int 规范化后的正整数并发数
func normalizeWorkers(requested int) int {
	if requested <= 0 {
		return runtime.GOMAXPROCS(0)
	}
	return requested
}

// resolveWorkers 按任务总数裁剪实际启动的工作Goroutine数量
// 入参: requested 请求的并发数, tasks 待执行任务总数
// 返回: int 不超过任务数的实际并发数
func resolveWorkers(requested, tasks int) int {
	if tasks <= 1 {
		return 1
	}
	return min(tasks, normalizeWorkers(requested))
}

// runWorkerSlots 使用共享惰性持久化工作池并发执行0至workers-1共workers个独立槽位任务，主Goroutine承担槽位0
// 入参: workers 并发槽位总数, fn 按槽位号执行的纯计算回调
func runWorkerSlots(workers int, fn func(slot int)) {
	if workers <= 0 {
		return
	}
	if workers == 1 {
		fn(0)
		return
	}
	batch := jxlSlotBatchPool.Get().(*jxlSlotBatch)
	batch.fn = fn
	batch.panicVal = nil
	batch.panicStack = nil
	batch.hasPanic = false
	batch.wg.Add(workers - 1)
	jxlGlobalWorkerPool.dispatchSlots(batch, workers)
	batch.runOne(0)
	batch.wg.Wait()
	hasPanic := batch.hasPanic
	panicVal := batch.panicVal
	panicStack := batch.panicStack
	batch.fn = nil
	batch.panicVal = nil
	batch.panicStack = nil
	jxlSlotBatchPool.Put(batch)
	if hasPanic {
		panic(&workerPanicError{value: panicVal, stack: panicStack})
	}
}

// runWorkers 使用共享惰性持久化工作池并发执行索引任务，任一任务失败或panic时取消其余任务并传播首个异常
// 入参: ctx 取消控制Context, workers 并发上限, tasks 任务总数, fn 按任务索引执行的回调函数
// 返回: error 首个任务错误或Context取消错误
func runWorkers(ctx context.Context, workers, tasks int, fn func(context.Context, int) error) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if tasks <= 0 {
		return nil
	}
	workers = resolveWorkers(workers, tasks)
	if workers <= 1 {
		var panicVal any
		var panicStack []byte
		var hasPanic bool
		var retErr error
		func() {
			defer func() {
				if r := recover(); r != nil {
					hasPanic = true
					panicVal = r
					panicStack = debug.Stack()
				}
			}()
			for i := range tasks {
				if err := ctx.Err(); err != nil {
					retErr = err
					return
				}
				if err := fn(ctx, i); err != nil {
					retErr = err
					return
				}
			}
			retErr = ctx.Err()
		}()
		if hasPanic {
			panic(&workerPanicError{value: panicVal, stack: panicStack})
		}
		return retErr
	}
	batch := jxlBatchPool.Get().(*jxlWorkerBatch)
	batch.runCtx.init(ctx)
	batch.tasks = tasks
	batch.fn = fn
	batch.next.Store(0)
	batch.firstErr = nil
	batch.panicVal = nil
	batch.panicStack = nil
	batch.hasPanic = false
	batch.wg.Add(workers - 1)
	jxlGlobalWorkerPool.dispatchBatch(batch, workers)
	batch.runLoop()
	batch.wg.Wait()
	reusable := batch.runCtx.finish()
	hasPanic := batch.hasPanic
	panicVal := batch.panicVal
	panicStack := batch.panicStack
	firstErr := batch.firstErr
	if reusable {
		batch.fn = nil
		batch.firstErr = nil
		batch.panicVal = nil
		batch.panicStack = nil
		batch.runCtx.parent = nil
		batch.runCtx.parentErr = nil
		batch.runCtx.done = nil
		jxlBatchPool.Put(batch)
	}
	if hasPanic {
		panic(&workerPanicError{value: panicVal, stack: panicStack})
	}
	if firstErr != nil {
		return firstErr
	}
	return ctx.Err()
}

// Error 返回包含原始panic值与调用栈的错误描述
// 返回: string 错误信息文本
func (e *workerPanicError) Error() string {
	return fmt.Sprintf("jxl worker panic: %v\n%s", e.value, e.stack)
}

// Unwrap 返回原始panic携带的底层error（非error时返回nil）
// 返回: error 底层错误对象
func (e *workerPanicError) Unwrap() error {
	err, _ := e.value.(error)
	return err
}

// Deadline 返回父上下文的截止时间
// 返回: time.Time 截止时刻, bool 是否设置了截止时间
func (c *jxlRunCtx) Deadline() (time.Time, bool) {
	return c.parent.Deadline()
}

// Done 按需惰性构建并缓存取消通知通道，避免未等待取消时的通道堆分配
// 返回: <-chan struct{} 取消通知只读通道
func (c *jxlRunCtx) Done() <-chan struct{} {
	c.mu.Lock()
	if c.done != nil {
		ch := c.done
		c.mu.Unlock()
		return ch
	}
	ch := make(chan struct{})
	c.done = ch
	if c.state.Load() != 0 {
		close(ch)
	}
	c.mu.Unlock()
	return ch
}

// Err 以无锁快路径读取当前批次状态，并发执行期间不重复调用父上下文Err
// 返回: error 取消或截止时间错误
func (c *jxlRunCtx) Err() error {
	switch c.state.Load() {
	case 0:
		return nil
	case 1:
		return context.Canceled
	default:
		return c.parentErr
	}
}

// Value 委托父上下文检索键值数据
// 入参: key 上下文键
// 返回: any 关联值
func (c *jxlRunCtx) Value(key any) any {
	return c.parent.Value(key)
}

// init 绑定父上下文并在其可取消时注册单次AfterFunc监听，不可取消上下文保持零分配
// 入参: parent 父上下文
func (c *jxlRunCtx) init(parent context.Context) {
	c.parent = parent
	c.parentErr = nil
	c.state.Store(0)
	c.done = nil
	c.stopParent = nil
	c.afterFuncUsed = false
	if parent.Done() != nil {
		c.mu.Lock()
		c.afterFuncUsed = true
		c.stopParent = context.AfterFunc(parent, c.cancelFromParent)
		c.mu.Unlock()
	}
}

// cancelFromParent 响应父上下文取消信号记录父错误并关闭已惰性创建的Done通道
func (c *jxlRunCtx) cancelFromParent() {
	c.mu.Lock()
	if c.parentErr == nil {
		err := c.parent.Err()
		if err == nil {
			err = context.Canceled
		}
		c.parentErr = err
	}
	c.stopParent = nil
	if c.state.CompareAndSwap(0, 2) && c.done != nil {
		close(c.done)
	}
	c.mu.Unlock()
}

// cancel 标记批次本地取消并关闭已惰性创建的Done通道
func (c *jxlRunCtx) cancel() {
	c.mu.Lock()
	if c.state.CompareAndSwap(0, 1) && c.done != nil {
		close(c.done)
	}
	c.mu.Unlock()
}

// finish 解除父上下文取消回调并返回该批次上下文是否安全可回池复用
// 返回: bool 确认无异步父取消回调待执行时返回true
func (c *jxlRunCtx) finish() bool {
	c.mu.Lock()
	stop := c.stopParent
	c.stopParent = nil
	usedAfter := c.afterFuncUsed
	c.mu.Unlock()
	if stop != nil {
		return stop()
	}
	return !usedAfter
}

// runLoop 在当前工作Goroutine上循环领取剩余索引任务并安全捕获错误与panic
func (b *jxlWorkerBatch) runLoop() {
	defer func() {
		if r := recover(); r != nil {
			b.mu.Lock()
			if !b.hasPanic {
				b.hasPanic = true
				b.panicVal = r
				b.panicStack = debug.Stack()
			}
			b.mu.Unlock()
			b.runCtx.cancel()
		}
	}()
	for {
		if b.runCtx.Err() != nil {
			return
		}
		idx := int(b.next.Add(1) - 1)
		if idx >= b.tasks {
			return
		}
		if err := b.fn(&b.runCtx, idx); err != nil {
			b.mu.Lock()
			if b.firstErr == nil {
				b.firstErr = err
			}
			b.mu.Unlock()
			b.runCtx.cancel()
			return
		}
	}
}

// runOne 执行单个槽位回调并安全捕获panic
// 入参: slot 当前槽位编号
func (b *jxlSlotBatch) runOne(slot int) {
	defer func() {
		if r := recover(); r != nil {
			b.mu.Lock()
			if !b.hasPanic {
				b.hasPanic = true
				b.panicVal = r
				b.panicStack = debug.Stack()
			}
			b.mu.Unlock()
		}
	}()
	b.fn(slot)
}

// dispatchBatch 从空闲栈LIFO复用或按需创建辅助工作Goroutine派发有上下文批次
// 入参: batch 并发批次, workers 总并发数（至少为2）
func (p *jxlWorkerPool) dispatchBatch(batch *jxlWorkerBatch, workers int) {
	need := workers - 1
	var localBuf [64]*jxlPoolWorker
	got := localBuf[:0]
	p.mu.Lock()
	take := min(need, len(p.idle))
	if take > 0 {
		if take > len(localBuf) {
			got = make([]*jxlPoolWorker, take)
		} else {
			got = localBuf[:take]
		}
		for i := range take {
			idx := len(p.idle) - 1
			w := p.idle[idx]
			p.idle[idx] = nil
			p.idle = p.idle[:idx]
			w.idleIdx = -1
			got[i] = w
		}
	}
	p.mu.Unlock()
	for _, w := range got {
		w.ch <- jxlWorkerTask{batch: batch}
	}
	for range need - take {
		go p.runWorker(jxlWorkerTask{batch: batch})
	}
}

// dispatchSlots 从空闲栈LIFO复用或按需创建辅助工作Goroutine派发纯槽位并行批次
// 入参: batch 纯槽位并发批次, workers 总并发槽位数（至少为2）
func (p *jxlWorkerPool) dispatchSlots(batch *jxlSlotBatch, workers int) {
	need := workers - 1
	var localBuf [64]*jxlPoolWorker
	got := localBuf[:0]
	p.mu.Lock()
	take := min(need, len(p.idle))
	if take > 0 {
		if take > len(localBuf) {
			got = make([]*jxlPoolWorker, take)
		} else {
			got = localBuf[:take]
		}
		for i := range take {
			idx := len(p.idle) - 1
			w := p.idle[idx]
			p.idle[idx] = nil
			p.idle = p.idle[:idx]
			w.idleIdx = -1
			got[i] = w
		}
	}
	p.mu.Unlock()
	for i, w := range got {
		w.ch <- jxlWorkerTask{slotBatch: batch, slot: i + 1}
	}
	for slot := take + 1; slot < workers; slot++ {
		go p.runWorker(jxlWorkerTask{slotBatch: batch, slot: slot})
	}
}

// runWorker 执行首个派发任务后进入空闲池等待复用，空闲超时或超出上限时自动退出
// 入参: first 首次派发的批次任务
func (p *jxlWorkerPool) runWorker(first jxlWorkerTask) {
	execJXLWorkerTask(first)
	w := &jxlPoolWorker{ch: make(chan jxlWorkerTask, 1), idleIdx: -1}
	timer := time.NewTimer(jxlWorkerIdleTimeout)
	defer timer.Stop()
	for {
		maxIdle := max(runtime.GOMAXPROCS(0)*2, 8)
		p.mu.Lock()
		if len(p.idle) >= maxIdle {
			p.mu.Unlock()
			return
		}
		w.idleIdx = len(p.idle)
		p.idle = append(p.idle, w)
		p.mu.Unlock()
		timer.Reset(jxlWorkerIdleTimeout)
		var task jxlWorkerTask
		select {
		case task = <-w.ch:
		case <-timer.C:
			p.mu.Lock()
			if w.idleIdx >= 0 {
				last := len(p.idle) - 1
				if w.idleIdx != last {
					moved := p.idle[last]
					p.idle[w.idleIdx] = moved
					moved.idleIdx = w.idleIdx
				}
				p.idle[last] = nil
				p.idle = p.idle[:last]
				w.idleIdx = -1
				p.mu.Unlock()
				return
			}
			p.mu.Unlock()
			task = <-w.ch
		}
		execJXLWorkerTask(task)
	}
}
