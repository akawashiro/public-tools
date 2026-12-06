// Unpack a single QKV projection directly into Q and stable VMM cache addresses,
// combining optional Q/K head normalization with RoPE. V is copied unmodified.
extern "C" __global__ void qkv_transform(float* out_q, const float* qkv, const W* bias,
    KV* keys, KV* values, const W* qnorm, const W* knorm,
    U head, U heads, U kv_heads, U eps, U theta, U pos, U tokens) {
    if (pos==~(U)0) pos=step_pos;
    U count=heads+2*kv_heads, token=blockIdx.x/count, h=blockIdx.x%count;
    const float* source=qkv+(token*count+h)*head;
    if (h>=heads+kv_heads) {
        KV* dest=values+(pos+token)*kv_heads*head+(h-heads-kv_heads)*head;
        for (U i=threadIdx.x;i<head;i+=blockDim.x) store_kv(dest,i,source[i]+(bias ? load_weight(bias,h*head+i) : 0.f));
        return;
    }
    bool key=h>=heads;
    KV* key_dest=key ? keys+(pos+token)*kv_heads*head+(h-heads)*head : nullptr;
    float* query_dest=key ? nullptr : out_q+(token*heads+h)*head;
    const W* norm=key ? knorm : qnorm;
    float scale=1.f;
    if (norm) {
        float sum=0;
        for (U i=threadIdx.x;i<head;i+=blockDim.x) { float x=source[i]+(bias ? load_weight(bias,h*head+i) : 0.f); sum+=x*x; }
        scale=rsqrtf(sum_block(sum)/float(head)+__uint_as_float((unsigned)eps));
    }
    for (U i=threadIdx.x*2;i<head;i+=blockDim.x*2) {
        float a=(source[i]+(bias ? load_weight(bias,h*head+i) : 0.f))*scale*(norm ? load_weight(norm,i) : 1.f);
        float b=(source[i+1]+(bias ? load_weight(bias,h*head+i+1) : 0.f))*scale*(norm ? load_weight(norm,i+1) : 1.f);
        float angle=rope_angle(i,head,pos+token,__uint_as_float((unsigned)theta));
        float sn=sinf(angle),cs=cosf(angle);
        if (key) {store_kv(key_dest,i,a*cs-b*sn);store_kv(key_dest,i+1,a*sn+b*cs);}
        else {query_dest[i]=a*cs-b*sn;query_dest[i+1]=a*sn+b*cs;}
    }
}
extern "C" __global__ void swiglu_pair(float* out, const float* gateup, U hidden, U count) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=hidden*count) return;
    U token=i/hidden,j=i%hidden;
    float x=gateup[token*2*hidden+j];
    out[i]=x/(1.f+expf(-x))*gateup[token*2*hidden+hidden+j];
}

// One warp handles one head; eight heads share a CTA. No block barriers.
extern "C" __global__ void qkv_transform_warp(float* out_q, const float* qkv, const W* bias,
    KV* keys, KV* values, const W* qnorm, const W* knorm,
    U head, U heads, U kv_heads, U eps, U theta, U pos, U tokens) {
    if (pos==~(U)0) pos=step_pos;
    U lane=threadIdx.x%32,index=blockIdx.x*8+threadIdx.x/32,count=heads+2*kv_heads;
    U token=index/count,h=index%count;
    if (token>=tokens) return;
    const float* source=qkv+(token*count+h)*head;
    if (h>=heads+kv_heads) {
        KV* dest=values+(pos+token)*kv_heads*head+(h-heads-kv_heads)*head;
        for (U i=lane;i<head;i+=32) store_kv(dest,i,source[i]+(bias ? load_weight(bias,h*head+i) : 0.f));
        return;
    }
    bool key=h>=heads;
    KV* key_dest=key ? keys+(pos+token)*kv_heads*head+(h-heads)*head : nullptr;
    float* query_dest=key ? nullptr : out_q+(token*heads+h)*head;
    const W* norm=key ? knorm : qnorm;
    float scale=1.f;
    if (norm) {
        float sum=0.f;
        for (U i=lane;i<head;i+=32) { float x=source[i]+(bias ? load_weight(bias,h*head+i) : 0.f); sum+=x*x; }
        for (int delta=16;delta;delta/=2) sum+=__shfl_down_sync(0xffffffff,sum,delta);
        sum=__shfl_sync(0xffffffff,sum,0);
        scale=rsqrtf(sum/float(head)+__uint_as_float((unsigned)eps));
    }
    for (U i=lane*2;i<head;i+=64) {
        float a=(source[i]+(bias ? load_weight(bias,h*head+i) : 0.f))*scale*(norm ? load_weight(norm,i) : 1.f);
        float b=(source[i+1]+(bias ? load_weight(bias,h*head+i+1) : 0.f))*scale*(norm ? load_weight(norm,i+1) : 1.f);
        float angle=rope_angle(i,head,pos+token,__uint_as_float((unsigned)theta));
        float sn=sinf(angle),cs=cosf(angle);
        if (key) {store_kv(key_dest,i,a*cs-b*sn);store_kv(key_dest,i+1,a*sn+b*cs);}
        else {query_dest[i]=a*cs-b*sn;query_dest[i+1]=a*sn+b*cs;}
    }
}
