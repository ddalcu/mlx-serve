// Adapted from Apple's rms_single_row; preserve its four-value reduction and BF16 rounding.
// One threadgroup per token normalizes its HC streams in turn, then writes the inject projection raw = normed @ iw.
const int token=threadgroup_position_in_grid.x;
const int tid=thread_index_in_threadgroup, lane=thread_index_in_simdgroup;
const int sg=simdgroup_index_in_threadgroup;
threadgroup float partial[32];
threadgroup float inv;
threadgroup float ipart[32*HC];
float ij[HC];
for(int j=0;j<HC;j++) ij[j]=0;
for(int h=0;h<HC;h++) {
  const long row=(long)token*HC+h;
  float xv[4], acc=0;
  for(int i=0;i<4;i++) {
    T val=x[row*H+tid*4+i];
    if(WR) {
      T delta=T(float(wo[(long)token*H+tid*4+i])*float(wi[token*HC+h]));
      val=T(float(val)+float(delta));
      stream[row*H+tid*4+i]=val;
    }
    xv[i]=float(val); acc+=xv[i]*xv[i];
  }
  acc=simd_sum(acc);
  if(sg==0)partial[lane]=0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(lane==0)partial[sg]=acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(sg==0) { acc=simd_sum(partial[lane]); if(lane==0)inv=metal::precise::rsqrt(acc/float(H)+eps); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(int i=0;i<4;i++) {
    int col=h*H+tid*4+i;
    T val=T(float(T(xv[i]*inv))*float(w[col]));
    normed[row*H+tid*4+i]=val;
    for(int j=0;j<HC;j++) ij[j]+=float(val)*float(iw[(long)col*HC+j]);
  }
}
for(int j=0;j<HC;j++) { float v=simd_sum(ij[j]); if(lane==0)ipart[sg*HC+j]=v; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if(sg==0) {
  const int nsg=H/128;
  for(int j=0;j<HC;j++) { float v=simd_sum(lane<nsg?ipart[lane*HC+j]:0.0f); if(lane==0)raw[token*HC+j]=T(v); }
}
