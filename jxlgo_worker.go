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
	"fmt"
	"runtime"
	"runtime/debug"
	"sync"
	"sync/atomic"
)

// workerPanicError 封装工作Goroutine捕获的panic值及其原始调用栈
type workerPanicError struct {
	value any
	stack []byte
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

// runWorkers 使用工作池并发执行索引任务，任一任务失败或panic时取消其余任务并传播首个异常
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
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	var next atomic.Int64
	var mu sync.Mutex
	var firstErr error
	var panicVal any
	var panicStack []byte
	var hasPanic bool
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			defer func() {
				if r := recover(); r != nil {
					mu.Lock()
					if !hasPanic {
						hasPanic = true
						panicVal = r
						panicStack = debug.Stack()
					}
					mu.Unlock()
					cancel()
				}
			}()
			for {
				if runCtx.Err() != nil {
					return
				}
				idx := int(next.Add(1) - 1)
				if idx >= tasks {
					return
				}
				if err := fn(runCtx, idx); err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					mu.Unlock()
					cancel()
					return
				}
			}
		}()
	}
	wg.Wait()
	if hasPanic {
		panic(&workerPanicError{value: panicVal, stack: panicStack})
	}
	if firstErr != nil {
		return firstErr
	}
	return ctx.Err()
}
