// FragmentBasedDPAlignmentRefinement's cycles by phase (-DFBR_PHASE_CLOCKS=ON, a diagnostic build): the first
// thread's clock64 between phase boundaries, summed over the blocks that reach the iterations

#ifndef __fbr_clocks_h__
#define __fbr_clocks_h__

enum {fbrcSetup, fbrcCC, fbrcKabsch, fbrcScore, fbrcFinal, fbrcBlocks, fbrcIterations, fbrcN};
enum {fbrcKinds = 4};

#ifdef FBR_PHASE_CLOCKS
// the counters since the last take, after the device has finished; zeroed
void TakeFbrClocks(unsigned long long out[fbrcKinds][fbrcN]);
#endif

#endif// __fbr_clocks_h__
