// tile_dp's block and cell counters (-DTILE_DP_COUNTERS=ON, a diagnostic build

#ifndef __tile_dp_counters_h__
#define __tile_dp_counters_h__

enum {tdpcBlocks, tdpcRows, tdpcConverged, tdpcOutside, tdpcWorking, tdpcCells, tdpcLaneSteps, tdpcN};

#ifdef TILE_DP_COUNTERS
// the counters since the last take, after the device has finished; zeroed
void TakeTileDPCounters(unsigned long long out[3][tdpcN]);
#endif

#endif// __tile_dp_counters_h__
