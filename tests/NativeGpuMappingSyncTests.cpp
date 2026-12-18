// CPU-only integration regression: exercise the real GemBacking mapping methods
// with DRM ioctls replaced at link time. No render node, GPU submission or
// kernel settings are used.
#include "graphics/native_gpu/gemBacking.h"
#include "graphics/native_gpu/nativeKfd.h"

#include <chrono>
#include <cstdarg>
#include <future>

using namespace std::chrono_literals;
using Libs::Graphics::NativeGpu::GemBacking;
using Libs::Graphics::NativeGpu::KfdEopEvent;
using Libs::Graphics::NativeGpu::KfdEopLog;

static std::promise<void> fence_entered, release_fence;
static auto fence_release = release_fence.get_future();
static std::atomic<bool> block_fence{false};
static std::atomic<unsigned> fence_calls{0};
static std::atomic<uint64_t> last_kfd_alloc_va{0};
static std::atomic<uint64_t> last_kfd_alloc_size{0};
static std::atomic<uint64_t> last_kfd_create_page_offset{0};
static std::atomic<unsigned> kfd_free_calls{0};
static std::atomic<unsigned> kfd_destroy_calls{0};
static std::atomic<bool> fail_kfd_create_event{false};

extern "C" int __wrap_ioctl(int, unsigned long request, ...) {
  va_list args;
  va_start(args, request);
  void *argument = va_arg(args, void *);
  va_end(args);
  if (request == DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT) {
    ++fence_calls;
    if (block_fence.exchange(false)) {
      fence_entered.set_value();
      fence_release.wait();
    }
  } else if (request == DRM_IOCTL_AMDGPU_GEM_USERPTR) {
    static uint32_t handle = 100;
    static_cast<drm_amdgpu_gem_userptr *>(argument)->handle = handle++;
  } else if (request == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) {
    auto *a = static_cast<kfd_ioctl_alloc_memory_of_gpu_args *>(argument);
    last_kfd_alloc_va = a->va_addr;
    last_kfd_alloc_size = a->size;
    a->handle = (static_cast<uint64_t>(a->gpu_id) << 32u) | 7ull;
    a->mmap_offset = 0;
  } else if (request == AMDKFD_IOC_FREE_MEMORY_OF_GPU) {
    ++kfd_free_calls;
  } else if (request == AMDKFD_IOC_CREATE_EVENT) {
    auto *a = static_cast<kfd_ioctl_create_event_args *>(argument);
    last_kfd_create_page_offset = a->event_page_offset;
    if (fail_kfd_create_event.load()) {
      errno = ENOMEM;
      return -1;
    }
    a->event_id = 3;
    a->event_slot_index = 3;
    a->event_page_offset = 0x8000000000000000ull;
  } else if (request == AMDKFD_IOC_DESTROY_EVENT) {
    ++kfd_destroy_calls;
  }
  return 0;
}

static void Check(bool ok, const char *message) {
  if (!ok) {
    std::fprintf(stderr, "NativeGpuMappingSyncTests: %s\n", message);
    std::abort();
  }
}

namespace Libs::Graphics::NativeGpu {
struct GemBackingMappingTest {
  static std::unique_ptr<GemBacking> Make() {
    std::unique_ptr<GemBacking> g(new GemBacking);
    g->m_size = GemBacking::BlockSize();
    g->m_mem_fd = ::memfd_create("mapping-sync-test", MFD_CLOEXEC);
    Check(g->m_mem_fd >= 0 && ::ftruncate(g->m_mem_fd, g->m_size) == 0,
          "memfd backing");
    g->m_blocks.resize(1);
    g->m_blocks[0].size = g->m_size;
    g->m_va_syncobj = 1; // all DRM calls are intercepted by __wrap_ioctl
    return g;
  }
  static void SetNet(GemBacking &g, uint64_t start, uint64_t size) {
    g.m_net[0] = {start, size};
  }
};
} // namespace Libs::Graphics::NativeGpu

int main() {
  auto gem = Libs::Graphics::NativeGpu::GemBackingMappingTest::Make();
  void *reservation = ::mmap(nullptr, 0x8000, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  Check(reservation != MAP_FAILED, "reserve host views");
  const auto base = reinterpret_cast<uint64_t>(reservation);
  Check(gem->MapView(base, 0x2000, 0, PROT_READ | PROT_WRITE), "MapView");
  Check(gem->IsBacked(base) && gem->IsGpuMapped(base) &&
            !gem->IsGpuWritable(base),
        "CPU view publication");
  Check(gem->BindView(base, 0x2000, 0), "first BindView");
  Check(gem->IsGpuWritable(base) && fence_calls == 1,
        "binding retains its fence wait");
  Check(gem->MapView(base + 0x4000, 0x2000, 0x4000, PROT_READ | PROT_WRITE),
        "second MapView");
  block_fence = true;
  auto writer = std::async(std::launch::async, [&] {
    return gem->BindView(base + 0x4000, 0x2000, 0x4000);
  });
  Check(fence_entered.get_future().wait_for(2s) == std::future_status::ready,
        "writer reached fence");
  auto reader = std::async(std::launch::async, [&] {
    uint64_t lo = 0, hi = 0;
    Check(gem->IsGpuMapped(base) && gem->IsBacked(base),
          "mapping queries while backing lock is held");
    Check(gem->GpuWritableRange(base + 4, &lo, &hi) && lo == base &&
              hi == base + 0x2000,
          "writable range while backing lock is held");
    Check(!gem->IsGpuMapped(base + 0x4000), "pending bind not published early");
  });
  Check(reader.wait_for(2s) == std::future_status::ready,
        "queries must finish before GPU fence is released");
  reader.get();
  release_fence.set_value();
  Check(writer.get() && fence_calls == 2,
        "one fence wait per bind, including explicit Finish");
  Check(gem->IsGpuWritable(base + 0x4000), "binding published after wait");
  const auto generation = gem->ViewsGeneration();
  Check(gem->UnbindView(base + 0x1000, 0x4000), "partial unbind");
  Check(gem->ViewsGeneration() > generation, "unbind invalidates query cache");
  Check(gem->IsGpuWritable(base) && !gem->IsGpuMapped(base + 0x1000) &&
            !gem->IsGpuMapped(base + 0x4000) &&
            gem->IsGpuWritable(base + 0x5000),
        "unbound hole and surviving tails");

  // External registration and a partial removal recreate both surviving
  // buffers. The index must publish those tails and their protection, with no
  // stale coverage of the removed hole.
  Check(gem->BindExternal(base + 0x2000, 0x3000, true), "external bind");
  Check(gem->IsGpuWritable(base + 0x3000) && !gem->IsBacked(base + 0x3000),
        "external query");
  Check(gem->UnbindExternal(base + 0x3000, 0x1000), "external partial unbind");
  Check(gem->IsGpuWritable(base + 0x2000) && !gem->IsGpuMapped(base + 0x3000) &&
            gem->IsGpuWritable(base + 0x4000),
        "external surviving tails");
  Check(gem->BindExternal(base + 0x2000, 0x1000, false),
        "external protection replacement");
  Check(gem->IsGpuMapped(base + 0x2000) && !gem->IsGpuWritable(base + 0x2000),
        "external read-only protection");
  // KfdEopEvent Linux 7.3+ user-allocated 32 KiB signal page ABI (mock KFD + memfd).
  {
    const int fake_drm = ::memfd_create("kfd-signal-test", MFD_CLOEXEC);
    Check(fake_drm >= 0 && ::ftruncate(fake_drm, 4096 * 8) == 0, "fake drm memfd");
    constexpr uint32_t kGpuId = 12792;
    constexpr uint64_t kVa = 0x6e0200000000ull;
    kfd_free_calls = 0;
    kfd_destroy_calls = 0;
    fail_kfd_create_event = false;
    {
      KfdEopEvent ev;
      const uint32_t id = ev.Stock(99, kGpuId, fake_drm, kVa);
      Check(id == 3, "KfdEopEvent::Stock returns created event id");
      Check(last_kfd_alloc_va.load() == kVa && last_kfd_alloc_size.load() == 4096 * 8,
            "KfdEopEvent allocates 32 KiB at signal_va");
      Check(last_kfd_create_page_offset.load() == ((static_cast<uint64_t>(kGpuId) << 32u) | 7ull),
            "KfdEopEvent passes BO handle in event_page_offset");
      Check(ev.SignalPage() != nullptr && ev.SignalPage()[3] == 1,
            "KfdEopEvent mmaps signal page via drm_fd and arms slot");
      KfdEopLog log;
      Check(log.Open(99, ev.SignalPage()), "KfdEopLog reuses shared signal page");
    }
    Check(kfd_destroy_calls.load() == 1, "KfdEopEvent destroys event on teardown");
    Check(kfd_free_calls.load() == 0, "KfdEopEvent does not free bound signal page BO");

    // Failed CREATE_EVENT must free the unused KFD signal BO.
    kfd_free_calls = 0;
    fail_kfd_create_event = true;
    {
      KfdEopEvent ev;
      Check(ev.Stock(99, kGpuId, fake_drm, kVa) == 0, "failed CREATE_EVENT returns 0");
    }
    Check(kfd_free_calls.load() == 1, "unused signal BO freed on CREATE_EVENT failure");
    fail_kfd_create_event = false;
    ::close(fake_drm);
  }

  gem.reset();

  // In a DeferVaSync scope the binds do not wait, under the lock or after it;
  // who takes the point waits once, and only then are the old translations
  // marked stale, before anybody sees the point as landed.
  {
    auto g = Libs::Graphics::NativeGpu::GemBackingMappingTest::Make();
    Libs::Graphics::NativeGpu::GemBackingMappingTest::SetNet(
        *g, base, 0x8000);
    auto map = [&](uint64_t at) {
      return g->MapView(base + at, 0x2000, at, PROT_READ | PROT_WRITE) &&
             g->BindView(base + at, 0x2000, at);
    };
    fence_calls = 0;
    const auto changes = g->VaChanges();
    uint64_t point = 0;
    {
      GemBacking::DeferVaSync defer(g.get());
      Check(map(0) && map(0x4000), "binds in a deferred scope");
      {
        GemBacking::DeferVaSync nested(g.get());
        Check(map(0x2000) && nested.Take() == 0, "a nested scope keeps it");
      }
      point = defer.Take();
    }
    Check(point != 0 && fence_calls == 0, "no fence wait in the scope");
    Check(g->IsGpuWritable(base + 0x4000), "published as bound");
    Check(g->VaChanges() == changes && !g->VaLanded(point),
          "not stale and not landed before the wait");
    Check(g->WaitVaUpdates(50, point - 1) && fence_calls == 1 &&
              !g->VaLanded(point),
          "a wait for an earlier point");
    const auto early = g->VaChanges();
    Check(g->WaitVaUpdates(50, point) && fence_calls == 2 &&
              g->VaLanded(point) && g->VaChanges() > early,
          "one wait lands them all and marks the translations stale");
    Check(g->WaitVaUpdates(50, point) && fence_calls == 2,
          "a landed point needs no ioctl");
    {
      GemBacking::DeferVaSync defer(g.get());
      Check(g->UnbindView(base, 0x2000) && map(0), "bind again");
    }
    Check(fence_calls == 3, "a scope left without Take waits once");
    const auto before = g->VaChanges();
    Check(g->UnbindView(base, 0x2000) && map(0) && fence_calls == 4 &&
              g->VaChanges() > before,
          "outside a scope each bind waits");
  }
  ::munmap(reservation, 0x8000);
  std::puts("NativeGpuMappingSyncTests: passed (mock DRM/KFD; no GPU used)");
}
