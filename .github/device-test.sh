#!/usr/bin/env bash
# Installiert App und Tests, führt sie aus und holt die Bildschirmfotos ab.
set -uo pipefail
app=io.github.pfeiferb72.puzzle

./gradlew --no-daemon --console=plain :app:installDebug :app:installDebugAndroidTest \
  2>&1 | tee device.log
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 1

adb logcat -c
adb shell am instrument -w "$app.test/androidx.test.runner.AndroidJUnitRunner" | tee -a device.log
adb logcat -d -s Puzzle AndroidRuntime | tee -a device.log

mkdir -p screenshots
adb exec-out run-as "$app" tar -cf - -C files/screenshots . | tar -xf - -C screenshots
ls -la screenshots

grep -q "^OK (" device.log
