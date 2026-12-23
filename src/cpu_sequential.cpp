#include "updaters.hpp"
namespace sw {
void apply_sequential(DeltaGraph& g, const Batch& b) {
  for (const Update& u : b) g.apply(u);
}
}  // namespace sw
