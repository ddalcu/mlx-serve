#!/bin/bash
# test_mlx_jaccl_wide_rdma.sh — hermetic fake-verbs regression test for
# patches/mlx-jaccl-wide-rdma.patch against lib/mlx-src (no GPU, no server,
# no TB5 hardware required).
#
# Extracts pristine JACCL sources from lib/mlx-src HEAD into a temp dir,
# applies patches/mlx-jaccl-wide-rdma.patch, compiles tcp.cpp/rdma.cpp/mesh.cpp
# against an in-process fake ibverbs fabric, and verifies:
#   - asymmetric links + delayed SEND CQEs (own-send launch liveness)
#   - bit-exact rank 0..N-1 reduction order (bf16/f32, in-place & out-of-place)
#   - exact send/recv SGE lengths and < 4 MiB per-QP posted RX
#   - zero extra MRs below 1 MiB and QP/CQ-before-MR-before-PD teardown order
#   - WidePool QOS_CLASS_USER_INTERACTIVE and NEON sum4 rank order/aliasing
#
# Skips cleanly (exit 0) when not on macOS or when lib/mlx-src is uninitialized.
set -euo pipefail

cd "$(dirname "$0")/.."
MLX_SRC="${MLX_SRC:-lib/mlx-src}"
PATCH="$(pwd)/patches/mlx-jaccl-wide-rdma.patch"

if [ "$(uname -s)" != "Darwin" ]; then
  echo "SKIP test_mlx_jaccl_wide_rdma: macOS-only JACCL transport"
  exit 0
fi

if [ ! -f "$MLX_SRC/mlx/distributed/jaccl/lib/jaccl/mesh.cpp" ]; then
  echo "SKIP test_mlx_jaccl_wide_rdma: $MLX_SRC is uninitialized"
  exit 0
fi

SDK_PATH="$(xcrun --sdk macosx --show-sdk-path 2>/dev/null || true)"
if [ -z "$SDK_PATH" ] || [ ! -f "$SDK_PATH/usr/include/infiniband/verbs.h" ]; then
  echo "SKIP test_mlx_jaccl_wide_rdma: macOS SDK lacks <infiniband/verbs.h>"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/src"
git -C "$MLX_SRC" archive HEAD mlx/distributed/jaccl/lib/jaccl tests/jaccl_tests.cpp | tar -x -C "$TMP/src"

(cd "$TMP/src" && git apply --check --whitespace=error-all -p1 "$PATCH" && git apply -p1 "$PATCH")
echo "PASS: patch applies cleanly (--whitespace=error-all)"

cat > "$TMP/driver.cpp" <<'CPP'
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <jaccl/mesh.h>
#include <jaccl/rdma.h>
#include <jaccl/reduction_ops.h>
#include <jaccl/threadpool.h>
#include <jaccl/types.h>

#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif

namespace {

struct FakeCQ {
  ibv_cq cq{};
  std::mutex mu;
  std::deque<ibv_wc> completions;
  std::deque<ibv_wc> delayed_sends;
};

struct PostedRecv {
  uint64_t wr_id;
  std::byte* addr;
  uint32_t length;
};

struct PendingSend {
  uint64_t wr_id;
  std::vector<std::byte> data;
  FakeCQ* send_cq;
  uint32_t qp_num;
};

struct FakeQP {
  ibv_qp qp{};
  FakeCQ* send_cq{};
  FakeCQ* recv_cq{};
  uint32_t dest_qp_num{};
  std::mutex mu;
  std::deque<PostedRecv> recv_queue;
  std::deque<PendingSend> pending_sends;
  size_t posted_rx_bytes{0};
};

FakeQP* fqp_of(ibv_qp* qp) {
  return static_cast<FakeQP*>(qp->qp_context);
}

FakeCQ* fcq_of(ibv_cq* cq) {
  return static_cast<FakeCQ*>(cq->cq_context);
}

ibv_wc make_wc(uint64_t wr_id, ibv_wc_opcode op, uint32_t qpn, uint32_t len) {
  ibv_wc wc{};
  wc.wr_id = wr_id;
  wc.status = IBV_WC_SUCCESS;
  wc.opcode = op;
  wc.qp_num = qpn;
  wc.byte_len = len;
  return wc;
}

class FakeFabric {
 public:
  FakeFabric() : saved_(jaccl::ibv()) {
    inst_ = this;
    for (int i = 0; i < 16; i++) {
      auto d = std::make_unique<ibv_device>();
      std::snprintf(d->name, sizeof(d->name), "fake_rdma_%d", i);
      devs_.push_back(std::move(d));
    }
    auto& w = jaccl::ibv();
    w.get_device_list = &get_device_list;
    w.free_device_list = &free_device_list;
    w.get_device_name = &get_device_name;
    w.open_device = &open_device;
    w.close_device = &close_device;
    w.alloc_pd = &alloc_pd;
    w.dealloc_pd = &dealloc_pd;
    w.create_cq = &create_cq;
    w.destroy_cq = &destroy_cq;
    w.create_qp = &create_qp;
    w.destroy_qp = &destroy_qp;
    w.query_port = &query_port;
    w.query_gid = &query_gid;
    w.query_qp = &query_qp;
    w.modify_qp = &modify_qp;
    w.reg_mr = &reg_mr;
    w.dereg_mr = &dereg_mr;
  }

  ~FakeFabric() {
    jaccl::ibv() = saved_;
    inst_ = nullptr;
  }

  jaccl::AllGatherFn make_all_gather(int rank, int size) {
    return [this, rank, size](const char* src, char* dst, size_t n_bytes) {
      std::unique_lock lk(ag_mu_);
      auto& slot = ag_slots_[ag_gen_[rank]++];
      slot.data.resize(size * n_bytes);
      std::memcpy(slot.data.data() + rank * n_bytes, src, n_bytes);
      if (++slot.arrived == size) {
        ag_cv_.notify_all();
      } else {
        ag_cv_.wait(lk, [&] { return slot.arrived == size; });
      }
      std::memcpy(dst, slot.data.data(), size * n_bytes);
    };
  }

  std::atomic<size_t> max_posted_rx_bytes{0};
  std::atomic<int> size_mismatches{0};
  std::atomic<int> active_qps{0};
  std::atomic<int> active_cqs{0};
  std::atomic<int> active_mrs{0};
  std::atomic<int> dereg_while_qp_alive{0};
  std::atomic<int> dealloc_pd_while_mr_alive{0};
  std::atomic<bool> delay_send_cqe{false};
  std::atomic<bool> asymmetric_delay{false};

 private:
  struct AgSlot {
    std::vector<char> data;
    int arrived{0};
  };

  static ibv_device** get_device_list(int* n) {
    auto& d = inst_->devs_;
    if (n) *n = static_cast<int>(d.size());
    auto** list = new ibv_device*[d.size() + 1]{};
    for (size_t i = 0; i < d.size(); i++) list[i] = d[i].get();
    return list;
  }
  static void free_device_list(ibv_device** l) { delete[] l; }
  static const char* get_device_name(ibv_device* d) { return d->name; }
  static ibv_context* open_device(ibv_device* d) {
    auto* ctx = new ibv_context{};
    ctx->device = d;
    ctx->ops.post_send = &post_send;
    ctx->ops.post_recv = &post_recv;
    ctx->ops.poll_cq = &poll_cq;
    return ctx;
  }
  static int close_device(ibv_context* c) { delete c; return 0; }
  static ibv_pd* alloc_pd(ibv_context* c) {
    auto* pd = new ibv_pd{};
    pd->context = c;
    return pd;
  }
  static int dealloc_pd(ibv_pd* pd) {
    std::lock_guard lk(inst_->mu_);
    if (inst_->pd_mrs_[pd] > 0 || inst_->pd_qps_[pd] > 0) {
      inst_->dealloc_pd_while_mr_alive.fetch_add(1);
    }
    inst_->pd_mrs_.erase(pd);
    inst_->pd_qps_.erase(pd);
    delete pd;
    return 0;
  }
  static ibv_cq* create_cq(ibv_context* c, int cqe, void*, ibv_comp_channel*, int) {
    auto* fcq = new FakeCQ{};
    fcq->cq.context = c;
    fcq->cq.cq_context = fcq;
    fcq->cq.cqe = cqe;
    inst_->active_cqs.fetch_add(1);
    return &fcq->cq;
  }
  static int destroy_cq(ibv_cq* cq) {
    inst_->active_cqs.fetch_sub(1);
    delete fcq_of(cq);
    return 0;
  }
  static ibv_qp* create_qp(ibv_pd* pd, ibv_qp_init_attr* a) {
    std::lock_guard lk(inst_->mu_);
    auto fqp = std::make_unique<FakeQP>();
    uint32_t qpn = inst_->next_qpn_++;
    fqp->qp.context = pd->context;
    fqp->qp.qp_context = fqp.get();
    fqp->qp.pd = pd;
    fqp->qp.send_cq = a->send_cq;
    fqp->qp.recv_cq = a->recv_cq;
    fqp->qp.qp_num = qpn;
    fqp->qp.state = IBV_QPS_RESET;
    fqp->qp.qp_type = a->qp_type;
    fqp->send_cq = fcq_of(a->send_cq);
    fqp->recv_cq = fcq_of(a->recv_cq);
    inst_->pd_qps_[pd]++;
    inst_->active_qps.fetch_add(1);
    auto& ref = inst_->qps_[qpn] = std::move(fqp);
    return &ref->qp;
  }
  static int destroy_qp(ibv_qp* qp) {
    std::lock_guard lk(inst_->mu_);
    inst_->pd_qps_[qp->pd]--;
    inst_->qps_.erase(qp->qp_num);
    inst_->active_qps.fetch_sub(1);
    return 0;
  }
  static int query_port(ibv_context*, uint8_t, ibv_port_attr* p) {
    *p = {};
    p->state = IBV_PORT_ACTIVE;
    p->gid_tbl_len = 1;
    p->lid = 1;
    return 0;
  }
  static int query_gid(ibv_context*, uint8_t, int idx, ibv_gid* g) {
    *g = {};
    if (idx == 0) {
      const uint8_t v[6] = {0xff, 0xff, 169, 254, 1, 1};
      std::memcpy(g->raw + 10, v, 6);
    }
    return 0;
  }
  static int query_qp(ibv_qp*, ibv_qp_attr* a, int, ibv_qp_init_attr*) {
    *a = {};
    a->qp_state = IBV_QPS_RTS;
    return 0;
  }
  static int modify_qp(ibv_qp* qp, ibv_qp_attr* a, int mask) {
    auto* fqp = fqp_of(qp);
    if (mask & IBV_QP_STATE) fqp->qp.state = a->qp_state;
    if (mask & IBV_QP_DEST_QPN) fqp->dest_qp_num = a->dest_qp_num;
    return 0;
  }
  static ibv_mr* reg_mr(ibv_pd* pd, void* addr, size_t len, int) {
    auto* mr = new ibv_mr{};
    mr->context = pd->context;
    mr->pd = pd;
    mr->addr = addr;
    mr->length = len;
    mr->lkey = 1;
    {
      std::lock_guard lk(inst_->mu_);
      inst_->pd_mrs_[pd]++;
    }
    inst_->active_mrs.fetch_add(1);
    return mr;
  }
  static int dereg_mr(ibv_mr* mr) {
    {
      std::lock_guard lk(inst_->mu_);
      if (inst_->pd_qps_[mr->pd] > 0) {
        inst_->dereg_while_qp_alive.fetch_add(1);
      }
      inst_->pd_mrs_[mr->pd]--;
    }
    inst_->active_mrs.fetch_sub(1);
    delete mr;
    return 0;
  }

  static void deliver(FakeQP* peer) {
    bool delay_send = inst_->delay_send_cqe.load();
    while (!peer->recv_queue.empty() && !peer->pending_sends.empty()) {
      auto r = peer->recv_queue.front();
      auto s = std::move(peer->pending_sends.front());
      peer->recv_queue.pop_front();
      peer->pending_sends.pop_front();
      peer->posted_rx_bytes -= r.length;
      if (s.data.size() != r.length) {
        inst_->size_mismatches.fetch_add(1);
      }
      uint32_t len = static_cast<uint32_t>(std::min<size_t>(s.data.size(), r.length));
      std::memcpy(r.addr, s.data.data(), len);
      {
        std::lock_guard lk(peer->recv_cq->mu);
        peer->recv_cq->completions.push_back(
            make_wc(r.wr_id, IBV_WC_RECV, peer->qp.qp_num, len));
      }
      auto swc = make_wc(s.wr_id, IBV_WC_SEND, s.qp_num, len);
      std::lock_guard lk(s.send_cq->mu);
      if (delay_send) {
        s.send_cq->delayed_sends.push_back(swc);
      } else {
        s.send_cq->completions.push_back(swc);
      }
    }
  }

  static int post_recv(ibv_qp* qp, ibv_recv_wr* wr, ibv_recv_wr** bad) {
    auto* fqp = fqp_of(qp);
    std::lock_guard lk(fqp->mu);
    for (auto* w = wr; w; w = w->next) {
      fqp->recv_queue.push_back({
          w->wr_id,
          reinterpret_cast<std::byte*>(w->sg_list[0].addr),
          w->sg_list[0].length});
      fqp->posted_rx_bytes += w->sg_list[0].length;
      size_t prev = inst_->max_posted_rx_bytes.load();
      while (fqp->posted_rx_bytes > prev &&
             !inst_->max_posted_rx_bytes.compare_exchange_weak(
                 prev, fqp->posted_rx_bytes)) {}
    }
    deliver(fqp);
    *bad = nullptr;
    return 0;
  }

  static int post_send(ibv_qp* qp, ibv_send_wr* wr, ibv_send_wr** bad) {
    auto* fqp = fqp_of(qp);
    // Asymmetric link delay: slow down odd-QPN directed links when enabled.
    if (inst_->asymmetric_delay.load() && (fqp->qp.qp_num & 1)) {
      std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
    FakeQP* peer = nullptr;
    {
      std::lock_guard lk(inst_->mu_);
      auto it = inst_->qps_.find(fqp->dest_qp_num);
      if (it != inst_->qps_.end()) peer = it->second.get();
    }
    assert(peer != nullptr);
    std::lock_guard lk(peer->mu);
    for (auto* w = wr; w; w = w->next) {
      auto* src = reinterpret_cast<const std::byte*>(w->sg_list[0].addr);
      peer->pending_sends.push_back({
          w->wr_id,
          {src, src + w->sg_list[0].length},
          fqp->send_cq,
          fqp->qp.qp_num});
    }
    deliver(peer);
    *bad = nullptr;
    return 0;
  }

  static int poll_cq(ibv_cq* cq, int num_entries, ibv_wc* wc) {
    auto* fcq = fcq_of(cq);
    std::lock_guard lk(fcq->mu);
    if (!fcq->completions.empty()) {
      int n = std::min<int>(num_entries, static_cast<int>(fcq->completions.size()));
      for (int i = 0; i < n; i++) {
        wc[i] = fcq->completions.front();
        fcq->completions.pop_front();
      }
      return n;
    }
    if (!fcq->delayed_sends.empty() && num_entries > 0) {
      wc[0] = fcq->delayed_sends.front();
      fcq->delayed_sends.pop_front();
      return 1;
    }
    return 0;
  }

  static inline FakeFabric* inst_{nullptr};
  jaccl::IBVWrapper saved_;
  std::vector<std::unique_ptr<ibv_device>> devs_;
  std::mutex mu_;
  uint32_t next_qpn_{1};
  std::unordered_map<uint32_t, std::unique_ptr<FakeQP>> qps_;
  std::unordered_map<ibv_pd*, int> pd_qps_;
  std::unordered_map<ibv_pd*, int> pd_mrs_;
  std::mutex ag_mu_;
  std::condition_variable ag_cv_;
  std::unordered_map<int, AgSlot> ag_slots_;
  std::array<int, 8> ag_gen_{};
};

uint16_t bf16_add_sw(uint16_t a, uint16_t b) {
  jaccl::bfloat16_t fa(0.0f), fb(0.0f);
  fa.bits_ = a;
  fb.bits_ = b;
  jaccl::bfloat16_t r = static_cast<float>(fa) + static_cast<float>(fb);
  return r.bits_;
}

std::vector<std::unique_ptr<jaccl::MeshGroup>> make_mesh(FakeFabric& fab, int size) {
  std::vector<std::vector<std::vector<std::string>>> per_rank(
      size, std::vector<std::vector<std::string>>(1, std::vector<std::string>(size)));
  int dev = 0;
  for (int i = 0; i < size; i++) {
    for (int j = 0; j < size; j++) {
      if (i != j) per_rank[i][0][j] = "fake_rdma_" + std::to_string(dev++);
    }
  }
  std::vector<std::unique_ptr<jaccl::MeshGroup>> groups(size);
  std::vector<std::thread> ts;
  for (int r = 0; r < size; r++) {
    ts.emplace_back([&, r] {
      groups[r] = std::make_unique<jaccl::MeshGroup>(
          r, per_rank[r], jaccl::SideChannel(r, size, fab.make_all_gather(r, size)));
    });
  }
  for (auto& t : ts) t.join();
  return groups;
}

template <typename Fn>
void run_ranks(int size, Fn&& fn) {
  std::vector<std::thread> ts;
  for (int r = 0; r < size; r++) ts.emplace_back([&, r] { fn(r); });
  for (auto& t : ts) t.join();
}

void run_suite(int size, bool chaos) {
  FakeFabric fab;
  fab.delay_send_cqe.store(chaos);
  fab.asymmetric_delay.store(chaos);
  auto groups = make_mesh(fab, size);
  int mrs_init = fab.active_mrs.load();

  // 1. Small (< 1 MiB) collective must allocate zero wide MRs.
  {
    std::vector<std::vector<float>> in(size, std::vector<float>(1024, 1.0f));
    std::vector<std::vector<float>> out(size, std::vector<float>(1024, 0.0f));
    run_ranks(size, [&](int r) {
      groups[r]->all_sum(in[r].data(), out[r].data(), 1024 * sizeof(float), jaccl::Float32);
    });
    assert(fab.active_mrs.load() == mrs_init);
    assert(out[0][0] == static_cast<float>(size));
  }

  // 2. Wide bf16 all_sum (2+ chunks + non-divisible tail, in-place & out-of-place).
  for (bool in_place : {false, true}) {
    size_t count = static_cast<size_t>(size) * (2 * 1920 * 512) + static_cast<size_t>(size) + 1;
    std::vector<std::vector<jaccl::bfloat16_t>> in(
        size, std::vector<jaccl::bfloat16_t>(count, jaccl::bfloat16_t(0.0f)));
    std::vector<std::vector<jaccl::bfloat16_t>> out(
        size, std::vector<jaccl::bfloat16_t>(count, jaccl::bfloat16_t(0.0f)));
    for (int r = 0; r < size; r++) {
      for (size_t i = 0; i < count; i++) {
        float base = (r == 0) ? 1000.0f : (r == 1) ? -1000.0f : float(r + 1);
        in[r][i] = jaccl::bfloat16_t(base + static_cast<float>((i * 13 + r * 7) % 19) * 0.125f);
      }
      if (in_place) out[r] = in[r];
    }
    run_ranks(size, [&](int r) {
      const void* src = in_place ? out[r].data() : in[r].data();
      groups[r]->all_sum(src, out[r].data(), count * 2, jaccl::BFloat16);
    });
    for (size_t i = 0; i < count; i++) {
      uint16_t exp = in[0][i].bits_;
      for (int r = 1; r < size; r++) exp = bf16_add_sw(exp, in[r][i].bits_);
      for (int r = 0; r < size; r++) assert(out[r][i].bits_ == exp);
    }
  }

  // 3. Wide all_gather (2 chunks + odd byte tail).
  {
    size_t n_bytes = 2 * 1920 * 1024 + 63;
    std::vector<std::vector<char>> in(size, std::vector<char>(n_bytes));
    std::vector<std::vector<char>> out(size, std::vector<char>(n_bytes * size, 0));
    for (int r = 0; r < size; r++) std::fill(in[r].begin(), in[r].end(), char('A' + r));
    run_ranks(size, [&](int r) {
      groups[r]->all_gather(in[r].data(), out[r].data(), n_bytes);
    });
    for (int r = 0; r < size; r++) {
      for (int p = 0; p < size; p++) {
        assert(out[r][p * n_bytes] == char('A' + p));
        assert(out[r][(p + 1) * n_bytes - 1] == char('A' + p));
      }
    }
  }

  // 4. Wide sum_scatter (2 chunks + tail).
  {
    size_t shard_elems = 2 * 1920 * 256 + 11;
    std::vector<std::vector<float>> in(size, std::vector<float>(shard_elems * size));
    std::vector<std::vector<float>> out(size, std::vector<float>(shard_elems, 0.0f));
    for (int r = 0; r < size; r++) std::fill(in[r].begin(), in[r].end(), float(r + 1));
    run_ranks(size, [&](int r) {
      groups[r]->sum_scatter(
          in[r].data(), out[r].data(), shard_elems * sizeof(float), jaccl::Float32);
    });
    float exp = float(size * (size + 1) / 2);
    for (int r = 0; r < size; r++) {
      assert(out[r].front() == exp && out[r].back() == exp);
    }
  }

  assert(fab.size_mismatches.load() == 0);
  assert(fab.max_posted_rx_bytes.load() < TB5_MAX_POSTED_RECV_BYTES);

  // 5. Clean destructor order: QPs/CQs before MRs before PDs.
  groups.clear();
  assert(fab.active_qps.load() == 0);
  assert(fab.active_cqs.load() == 0);
  assert(fab.active_mrs.load() == 0);
  assert(fab.dereg_while_qp_alive.load() == 0);
  assert(fab.dealloc_pd_while_mr_alive.load() == 0);
}

} // namespace

int main() {
  // Non-associative NEON sum4 rank order + aliasing.
  {
    constexpr size_t n = 131;
    std::vector<float> a(n, 1e8f), b(n, -1e8f), c(n, 1.0f), d(n, 1.0f), o(n, 0.0f);
    jaccl::SumOp<float>{}(a.data(), b.data(), c.data(), d.data(), o.data(), n);
    for (float v : o) assert(v == 2.0f);
    jaccl::SumOp<float>{}(a.data(), b.data(), c.data(), d.data(), c.data(), n);
    for (float v : c) assert(v == 2.0f);
  }

  // WidePool helper threads run at QOS_CLASS_USER_INTERACTIVE.
#if defined(__APPLE__)
  {
    jaccl::WidePool pool(4);
    std::atomic<int> bad_qos{0}, hits{0};
    struct QosOp {
      std::atomic<int>* bad;
      std::atomic<int>* hits;
      pthread_t main_tid;
      void operator()(const float* src, float* dst, size_t n) const {
        if (!pthread_equal(pthread_self(), main_tid)) {
          qos_class_t q = QOS_CLASS_UNSPECIFIED;
          int rel = 0;
          pthread_get_qos_class_np(pthread_self(), &q, &rel);
          if (q != QOS_CLASS_USER_INTERACTIVE) bad->fetch_add(1);
          hits->fetch_add(1);
        }
        for (size_t i = 0; i < n; i++) dst[i] += src[i];
      }
    };
    std::vector<float> fa(256 * 1024, 1.0f), fb(256 * 1024, 2.0f);
    pool.parallel_reduce_inplace(
        fa.data(), fb.data(), fa.size(), QosOp{&bad_qos, &hits, pthread_self()});
    assert(bad_qos.load() == 0 && hits.load() >= 1);
    assert(fb.front() == 3.0f && fb.back() == 3.0f);
  }
#endif

  for (bool chaos : {false, true}) {
    for (int size : {2, 3, 4}) {
      run_suite(size, chaos);
    }
  }
  std::cout << "PASS: wide RDMA normal + asymmetric/delayed-SEND-CQE suites (sizes 2,3,4)\n";
  return 0;
}
CPP

JACCL_LIB="$TMP/src/mlx/distributed/jaccl/lib"
clang++ -std=c++20 -O2 -mmacosx-version-min=26.2 -Wall -Wextra -Wno-unused-parameter \
  -I"$JACCL_LIB" \
  "$TMP/driver.cpp" \
  "$JACCL_LIB/jaccl/tcp.cpp" \
  "$JACCL_LIB/jaccl/rdma.cpp" \
  "$JACCL_LIB/jaccl/mesh.cpp" \
  -o "$TMP/driver"

timeout 60 "$TMP/driver"
