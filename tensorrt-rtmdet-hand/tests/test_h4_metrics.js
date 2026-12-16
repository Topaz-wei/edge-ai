// 单目标重复、忽略区域优先级、业务阈值和空图的回归检查。
const assert = require('node:assert/strict')
const metrics = require('../scripts/h4_metrics.js')
const box = [0,0,30,30]
const other = [50,50,60,60]
const frames = [{hands:[{box},{box:other,ignore:true}]},{hands:[]}]
const result = metrics(frames,{
    clean:[[[...other,.95],[...box,.9]],[]],
    duplicate:[[[...box,.9],[...box,.8]],[[...other,.7]]],
    low:[[[...box,Math.fround(.3)]],[]],
    shift:[[[5,0,35,30,.95]],[]]
})
assert.equal(result.clean.map,1)
assert.equal(result.clean.fp,0)
assert.equal(result.duplicate.tp,1)
assert.equal(result.duplicate.fp,2)
assert.equal(result.low.fn,1)
assert.equal(result.low.ap50,1)
assert.equal(result.shift.ap50,1)
assert.equal(result.shift.ap75,0)
