import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:hiragana_demo/src/data/models.dart';

void main() {
  final raw =
      jsonDecode(
            File('assets/metrics/official_metrics.json').readAsStringSync(),
          )
          as Map<String, dynamic>;
  final report = OfficialReport.fromJson(raw);

  test('covers the four canonical models once each', () {
    expect(report.models.map((m) => m.key).toSet(), {
      'resnet18',
      'vgg16',
      'densenet121',
      'mobilenetv3_small',
    });
    expect(report.models, hasLength(4));
  });

  test('describes the frozen test split', () {
    expect(report.datasetVersion, 'etl7-hiragana46-clean-v1');
    expect(report.split, 'test');
    expect(report.nSamples, 2415);
  });

  test('ok models carry metrics and benchmark, missing models carry none', () {
    for (final m in report.models) {
      switch (m.status) {
        case ArtifactStatus.ok:
          expect(m.metrics, isNotNull, reason: m.key);
          expect(m.benchmark, isNotNull, reason: m.key);
        case ArtifactStatus.partial:
          expect(m.metrics, isNotNull, reason: m.key);
        case ArtifactStatus.missing:
          expect(m.metrics, isNull, reason: m.key);
          expect(m.benchmark, isNull, reason: m.key);
      }
    }
  });

  test('error counts agree with accuracy on the same split', () {
    for (final m in report.models.where((m) => m.metrics != null)) {
      final metrics = m.metrics!;
      expect(metrics.nSamples, report.nSamples, reason: m.key);
      final fromAccuracy = (metrics.nSamples * (1 - metrics.accuracy)).round();
      expect(metrics.nErrors, fromAccuracy, reason: m.key);
    }
  });
}
