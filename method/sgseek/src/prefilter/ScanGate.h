/* The scan gate: while closed, RunAaScan waits so the search's letter * scan has the device; the search opens
 * it. Open by default. * */
#ifndef __ScanGate_h__
#define __ScanGate_h__

// Closes or opens the gate; opening wakes every waiter.
void ScanGate(bool closed);
// Waits until the gate is open; the seconds waited.
double AwaitScanGate();

#endif// __ScanGate_h__
