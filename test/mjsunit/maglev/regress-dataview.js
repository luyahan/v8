// Copyright 2024 the V8 project authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.
//
// Flags: --allow-natives-syntax --maglev 

function makeFloatBuffer(size) {
    var buffer = new ArrayBuffer(size * 24);
    var view = new DataView(buffer);
    for (var i = 0; i < size; i++) {
        view.setFloat64(i * 24, Math.log10(i + 1));
        view.setFloat64(i * 24 + 8, Math.sqrt(i));
        view.setFloat64(i * 16 + 16, Math.cos(i));
    }
    return buffer;
}

function doOneFloatIterationDV(buffer) {
    var sum = 0;
    var view = new DataView(buffer);
    for (var i = 0; i < view.byteLength; i += 24) {
        sum += view.getFloat64(i);
        sum += view.getFloat64(i + 8);
        sum += view.getFloat64(i + 12);
    }
}

buffer = makeFloatBuffer(100);
%PrepareFunctionForOptimization(doOneFloatIterationDV);
doOneFloatIterationDV(buffer);
doOneFloatIterationDV(buffer);
%OptimizeMaglevOnNextCall(doOneFloatIterationDV);
doOneFloatIterationDV(buffer);