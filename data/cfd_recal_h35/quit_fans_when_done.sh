#!/bin/bash
# Waits for the recalibration queue to end, then quits Macs Fan Control so the fans return to macOS automatic control.
cd "$(dirname "$0")"
until grep -q "RECAL RUNS DONE" queue.log || ! pgrep -f run_recal.sh >/dev/null; do sleep 60; done
osascript -e 'tell application id "com.crystalidea.macsfancontrol" to quit' >> fans.log 2>&1
sleep 10; echo "$(date '+%F %T') quit Macs Fan Control; still running: $(pgrep -f 'Macs Fan Control.app/Contents/MacOS' || echo no)" >> fans.log
