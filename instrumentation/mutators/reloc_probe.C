/*
 *  reloc_probe.C — force Dyninst to relocate whole AMDGPU functions, and nothing else.
 *
 *  Inserts an empty snippet (BPatch_nullExpr) at the entry of each named function. Any
 *  instrumentation relocates the function, so every block moves, including the
 *  s_getpc_b64 + s_add_u32/s_addc_u32 -> s_swappc_b64 call idiom and the s_setpc_b64
 *  s[30:31] return; the snippet itself adds no code of its own to the kernel's effect.
 *  Needs nothing beyond plain binary rewriting (no hostcall runtime, no calls).
 *
 *  Before rewriting it prints, per function, how many s_getpc_b64, s_swappc_b64 and
 *  s_setpc_b64 it has.
 *
 *  Usage: reloc_probe <in.co> <out.co> <function>...
 */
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
#include "Instruction.h"

using namespace Dyninst;
BPatch bpatch;

int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "usage: " << argv[0] << " <in.co> <out.co> <function>...\n";
    return EXIT_FAILURE;
  }
  BPatch_binaryEdit *bin = bpatch.openBinary(argv[1], false);
  if (!bin) { std::cerr << "reloc_probe: cannot open " << argv[1] << "\n"; return EXIT_FAILURE; }
  BPatch_image *img = bin->getImage();

  BPatch_nullExpr nothing;
  for (int i = 3; i < argc; ++i) {
    BPatch_Vector<BPatch_function *> fs;
    if (!img->findFunction(argv[i], fs, true, false, true) || fs.empty()) {
      std::cerr << "reloc_probe: no function " << argv[i] << "\n";
      return EXIT_FAILURE;
    }
    BPatch_function *f = fs[0];

    int getpc = 0, swappc = 0, setpc = 0;
    std::set<BPatch_basicBlock *> blocks;
    if (f->getCFG() && f->getCFG()->getAllBasicBlocks(blocks)) {
      for (BPatch_basicBlock *bb : blocks) {
        std::vector<std::pair<InstructionAPI::Instruction, Address>> insns;
        if (!bb->getInstructions(insns)) continue;
        for (auto &ia : insns) {
          std::string const m = ia.first.format();
          getpc += m.find("GETPC") != std::string::npos;
          swappc += m.find("SWAPPC") != std::string::npos;
          setpc += m.find("SETPC") != std::string::npos;
        }
      }
    }
    std::cout << "reloc_probe: " << argv[i] << " getpc=" << getpc << " swappc=" << swappc
              << " setpc=" << setpc << "\n";

    std::vector<BPatch_point *> *entry = f->findPoint(BPatch_entry);
    if (!entry || entry->empty() || !bin->insertSnippet(nothing, *entry)) {
      std::cerr << "reloc_probe: cannot instrument the entry of " << argv[i] << "\n";
      return EXIT_FAILURE;
    }
  }
  if (!bin->writeFile(argv[2])) { std::cerr << "reloc_probe: writeFile failed\n"; return EXIT_FAILURE; }
  std::cout << "reloc_probe: wrote " << argv[2] << "\n";
  return EXIT_SUCCESS;
}
