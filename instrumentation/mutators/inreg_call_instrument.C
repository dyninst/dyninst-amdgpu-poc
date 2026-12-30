/*
 *  inreg_call_instrument.C — validation mutator for calls whose arguments are in s0-s3.
 *
 *  The mutatee (mutatees/vaddinreg.cpp, built through LLVM IR with 'inreg' arguments)
 *  calls mix() with its four integer arguments in s0-s3, set just before s_swappc_b64.
 *  Instrumentation must treat them as live there: a snippet that reused one of them as a
 *  scratch register would change mix()'s result.
 *
 *  Two checks:
 *   1. Liveness: before each s_swappc_b64 in the kernel, Dyninst's LivenessAnalyzer must
 *      report s0-s3 live (through the calling convention, or the callee's reads). Printed
 *      per register; any dead one makes the mutator fail.
 *   2. A probe, hc_write_id(1), inserted right before the call (between the argument
 *      set-up and s_swappc_b64), plus the usual hc_open/hc_write_id(0) at entry and
 *      hc_close at exit. The harness then runs the kernel: C == A + B means the arguments
 *      survived the probe.
 *
 *  Usage: inreg_call_instrument <in.co> <out.co> <kernel> <hostcall_lib>
 *  Env:   INREG_LIVENESS_ONLY=1  report liveness and exit without instrumenting.
 */
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "BPatch.h"
#include "BPatch_basicBlock.h"
#include "BPatch_binaryEdit.h"
#include "BPatch_flowGraph.h"
#include "BPatch_function.h"
#include "BPatch_point.h"
#include "BPatch_snippet.h"
#include "CFG.h"
#include "Instruction.h"
#include "Location.h"
#include "liveness.h"
#include "registers/MachRegister.h"
#include "registers/AMDGPU/amdgpu_gfx908_regs.h"
#include "registers/AMDGPU/amdgpu_gfx90a_regs.h"
#include "registers/AMDGPU/amdgpu_gfx940_regs.h"
#include "registers/AMDGPU/amdgpu_gfx950_regs.h"

using namespace Dyninst;
BPatch bpatch;

static BPatch_function *find(BPatch_image *img, const char *name) {
  BPatch_Vector<BPatch_function *> fs;
  if (!img->findFunction(name, fs, true, false, /*incUninstrumentable=*/true) || fs.empty())
    return nullptr;
  return fs[0];
}

// s0-s3 of the function's generation.
#define INREG_S0_S3(NS) {NS::s0, NS::s1, NS::s2, NS::s3}
static std::vector<MachRegister> argumentSgprs(Architecture arch) {
  switch (arch) {
    case Arch_amdgpu_gfx908: return INREG_S0_S3(amdgpu_gfx908);
    case Arch_amdgpu_gfx90a: return INREG_S0_S3(amdgpu_gfx90a);
    case Arch_amdgpu_gfx940: return INREG_S0_S3(amdgpu_gfx940);
    case Arch_amdgpu_gfx950: return INREG_S0_S3(amdgpu_gfx950);
    default: return std::vector<MachRegister>(4);
  }
}

int main(int argc, char **argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0] << " <in.co> <out.co> <kernel> <hostcall_lib>\n";
    return EXIT_FAILURE;
  }
  const char *in = argv[1], *out = argv[2], *kernelName = argv[3], *lib = argv[4];
  bool const livenessOnly = getenv("INREG_LIVENESS_ONLY") != nullptr;

  BPatch_binaryEdit *bin = bpatch.openBinary(in, /*openDependencies=*/true);
  if (!bin) { std::cerr << "open failed\n"; return EXIT_FAILURE; }
  if (!livenessOnly && !bin->loadLibrary(lib)) { std::cerr << "load " << lib << " failed\n"; return EXIT_FAILURE; }
  BPatch_image *img = bin->getImage();
  BPatch_function *kernel = find(img, kernelName);
  if (!kernel) { std::cerr << "no kernel '" << kernelName << "'\n"; return EXIT_FAILURE; }

  // 1. Liveness before each s_swappc_b64.
  ParseAPI::Function *pf = ParseAPI::convert(kernel);
  Architecture const arch = pf->region()->getArch();
  std::vector<MachRegister> const args = argumentSgprs(arch);
  for (MachRegister const &r : args)
    if (!r.isValid()) { std::cerr << "s0-s3 not found for this architecture\n"; return EXIT_FAILURE; }

  LivenessAnalyzer la(arch, pf->obj()->cs()->getAddressWidth());
  std::vector<Address> calls;
  int dead = 0;
  std::vector<ParseAPI::Block *> blocks(pf->blocks().begin(), pf->blocks().end());
  std::sort(blocks.begin(), blocks.end(),
            [](ParseAPI::Block *a, ParseAPI::Block *b) { return a->start() < b->start(); });
  for (ParseAPI::Block *b : blocks) {
    ParseAPI::Block::Insns insns;
    b->getInsns(insns);
    for (auto &p : insns) {
      std::string const m = p.second.format();
      if (m.find("swappc") == std::string::npos && m.find("SWAPPC") == std::string::npos) continue;
      calls.push_back(p.first);
      ParseAPI::InsnLoc il(b, p.first, p.second);
      LivenessSet const live = la.query(ParseAPI::Location(pf, il), LivenessAnalyzer::Before);
      std::cout << "inreg_call: before " << m << " @ 0x" << std::hex << p.first << std::dec << ":";
      if (!live.isValid()) { std::cout << " QUERY_FAILED\n"; ++dead; continue; }
      for (int k = 0; k < 4; ++k) {
        bool const isLive = live.contains(args[k]);
        std::cout << " s" << k << "=" << (isLive ? "live" : "DEAD");
        if (!isLive) ++dead;
      }
      std::cout << "\n";
    }
  }
  if (calls.empty()) { std::cerr << "inreg_call: no s_swappc_b64 in " << kernelName << "\n"; return EXIT_FAILURE; }
  std::cout << "inreg_call: liveness " << (dead ? "WRONG" : "OK") << " (" << calls.size()
            << " call(s), " << dead << " argument register(s) reported dead)\n";
  if (dead) return 2;
  if (livenessOnly) return EXIT_SUCCESS;

  // 2. Probes: entry/exit hostcalls, and hc_write_id(1) right before each call.
  BPatch_function *hcOpen = find(img, "hc_open"), *hcWrite = find(img, "hc_write_id"),
                  *hcClose = find(img, "hc_close");
  if (!hcOpen || !hcWrite || !hcClose) { std::cerr << "missing hc_* hooks\n"; return EXIT_FAILURE; }
  BPatch_Vector<BPatch_snippet *> noArgs;
  BPatch_constExpr id0(0), id1(1);
  BPatch_Vector<BPatch_snippet *> idArg0{&id0}, idArg1{&id1};
  if (auto *e = kernel->findPoint(BPatch_entry)) {
    bin->insertSnippet(BPatch_funcCallExpr(*hcOpen, noArgs), *e, BPatch_callBefore, BPatch_lastSnippet);
    bin->insertSnippet(BPatch_funcCallExpr(*hcWrite, idArg0), *e, BPatch_callBefore, BPatch_lastSnippet);
  }
  if (auto *x = kernel->findPoint(BPatch_exit))
    bin->insertSnippet(BPatch_funcCallExpr(*hcClose, noArgs), *x, BPatch_callBefore, BPatch_lastSnippet);
  for (Address a : calls) {
    BPatch_point *pt = kernel->findPoint(a);
    if (!pt || !bin->insertSnippet(BPatch_funcCallExpr(*hcWrite, idArg1), *pt, BPatch_callBefore,
                                   BPatch_lastSnippet)) {
      std::cerr << "inreg_call: could not insert the probe before the call at 0x" << std::hex << a << "\n";
      return EXIT_FAILURE;
    }
    std::cout << "inreg_call: probe before the call at 0x" << std::hex << a << std::dec << "\n";
  }

  if (!bin->writeFile(out)) { std::cerr << "write failed\n"; return EXIT_FAILURE; }
  std::cout << "wrote " << out << "\n";
  return EXIT_SUCCESS;
}
