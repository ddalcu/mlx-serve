const long qS[4] = {q_strides[0], q_strides[1], q_strides[2], q_strides[3]};
const long blS[3] = {blocks_strides[0], blocks_strides[1], blocks_strides[2]};
const long kqS[4] = {kq_strides[0], kq_strides[1], kq_strides[2], kq_strides[3]};
const long vqS[4] = {vq_strides[0], vq_strides[1], vq_strides[2], vq_strides[3]};
#ifdef QSA_TWO_SEG
const long pkS[4] = {pk_strides[0], pk_strides[1], pk_strides[2], pk_strides[3]};
const long pvS[4] = {pv_strides[0], pv_strides[1], pv_strides[2], pv_strides[3]};
#endif
