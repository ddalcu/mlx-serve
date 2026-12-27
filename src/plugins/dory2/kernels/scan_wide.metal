// Update four value rows in parallel with the same key. Each component
// of the vector keeps the reduction order of a single-row scan.
const uint lane = thread_index_in_simdgroup;
const uint row = thread_position_in_grid.y*4;
const uint head = row/32;
const uint key = (head/12)*32+lane;
const uint base = row*32+lane;
const device bfloat2 *vec = (const device bfloat2*)vkq;
float4 a, b;
for (uint i=0;i<4;++i) {
    float2 pair=((device const float2*)prior)[base+32*i];
    a[i]=pair.x; b[i]=pair.y;
}
#pragma unroll 2
for (uint t=0;t<uint(vkq_shape[1]); ++t) {
    const uint offset=t*11264;
    const uint g=t*384+head;
    a*=gates[g]; b*=gates[g];
    #pragma unroll
    for(uint u=0;u<3;++u) {
        float2 kp=float2(vec[offset/2+4608+256*u+key]);
        float4 v=float4(((device const bfloat4*)vkq)[(offset+3072*u+row)/4]);
        float4 dot=a*kp.x;
        dot+=b*kp.y;
        float4 delta=(v-simd_sum(dot))*gates[g+96+96*u];
        a+=kp.x*delta;
        b+=kp.y*delta;
    }
    float2 q=float2(vec[offset/2+5376+key]);
    float4 y=a*q.x;
    y+=b*q.y;
    y=simd_sum(y);
    if(lane==0)((device bfloat4*)result)[(t*3072+row)/4]=bfloat4(y);
}
for(uint i=0;i<4;++i)((device float2*)updated)[base+32*i]=float2(a[i],b[i]);
