// 单类检测评估。每图按分数降序匹配，优先真实目标，再排除忽略区域。
function overlap(a,b) {
    const width = Math.max(0, Math.min(a[2],b[2])-Math.max(a[0],b[0]))
    const height = Math.max(0, Math.min(a[3],b[3])-Math.max(a[1],b[1]))
    return width*height
}
function area(a) {
    return (a[2]-a[0])*(a[3]-a[1])
}
function measure(frames, predictions, threshold) {
    const ranked = []
    let total = 0
    for (const [i,frame] of frames.entries()) {
        const valid = frame.hands.filter(h=>!h.ignore)
        const used = new Set()
        total += valid.length
        for (const box of [...predictions[i]].sort((a,b)=>b[4]-a[4])) {
            if (area(box)<=0) continue
            let best = -1
            let max = threshold
            valid.forEach(({box:target},j)=>{
                if (used.has(j)) return
                const intersection = overlap(box,target)
                const value = intersection/(area(box)+area(target)-intersection)
                if (value>=max) {
                    max = value
                    best = j
                }
            })
            if (best>=0) used.add(best)
            else if (frame.hands.some(h=>h.ignore && overlap(box,h.box)>=.5*area(box))) continue
            ranked.push({id:frame.id,score:box[4],hit:best>=0})
        }
    }
    ranked.sort((a,b)=>b.score-a.score)
    let hits=0, tp=0, fp=0
    const curve = Array(101).fill(0)
    for (const [index,item] of ranked.entries()) {
        hits+=Number(item.hit)
        if (item.score>Math.fround(.3)) {
            if (item.hit) tp++
            else fp++
        }
        for (let i=0; i<=100 && i*total<=hits*100; i++)
            curve[i]=Math.max(curve[i],hits/(index+1))
    }
    return {total,tp,fp,fn:total-tp,precision:tp+fp?tp/(tp+fp):null,recall:total?tp/total:null,
            ap:total?curve.reduce((a,b)=>a+b,0)/101:null}
}
function metrics(frames,predictions) {
    const result={}
    for (const [mode,boxes] of Object.entries(predictions)) {
        const {ap,...counts}=measure(frames,boxes,.5)
        const aps=Array.from({length:10},(_,i)=>measure(frames,boxes,(50+i*5)/100).ap)
        result[mode]={...counts,ap50:ap,ap75:aps[5],map:ap===null?null:aps.reduce((a,b)=>a+b,0)/10}
    }
    return result
}
if(typeof module!=='undefined') module.exports=metrics
