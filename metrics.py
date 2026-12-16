from detector import classify

def metrics(rows, low=.3, high=.7):
    ok=[r for r in rows if r.get("status")=="ok"]
    tp=tn=fp=fn=0
    decided=correct=0
    uncertain={"real":0,"ai":0}
    for r in ok:
        y=r["source_label"]; p=r["ai_score"]
        if y=="ai":
            if p>=.5: tp+=1
            else: fn+=1
        else:
            if p>=.5: fp+=1
            else: tn+=1
        v=classify(p,low,high)
        if v=="uncertain": uncertain[y]+=1
        else: decided+=1; correct+=v==y
    def div(a,b): return a/b if b else None
    recall=div(tp,tp+fn); specificity=div(tn,tn+fp)
    positives=[r["ai_score"] for r in ok if r["source_label"]=="ai"]
    negatives=[r["ai_score"] for r in ok if r["source_label"]=="real"]
    auc=div(sum((p>n)+.5*(p==n) for p in positives for n in negatives),len(positives)*len(negatives))
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,accuracy=div(tp+tn,len(ok)),precision=div(tp,tp+fp),recall=recall,f1=div(2*tp,2*tp+fp+fn),balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None,roc_auc=auc,coverage=div(decided,len(ok)),accuracy_decided=div(correct,decided),uncertain_rate=div(len(ok)-decided,len(ok)),uncertain_by_label=uncertain,success=len(ok),errors=len(rows)-len(ok),mean_ai_by_label={k:div(sum(r["ai_score"] for r in ok if r["source_label"]==k),sum(r["source_label"]==k for r in ok)) for k in ("real","ai")})
