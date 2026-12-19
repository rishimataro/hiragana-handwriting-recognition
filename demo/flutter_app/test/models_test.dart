import 'package:flutter_test/flutter_test.dart';
import 'package:hiragana_demo/src/data/models.dart';

void main() {
  group('ModelInfo.fromJson', () {
    test('parses an ok model with metrics and benchmark', () {
      final info = ModelInfo.fromJson({
        'key': 'mobilenetv3_small',
        'display_name': 'MobileNetV3-Small',
        'status': 'ok',
        'run_id': 'run-1',
        'checkpoint_epoch': 30,
        'source': 'artifacts/metrics/mobilenetv3_final_test/',
        'metrics': {
          'accuracy': 0.9892339544513458,
          'macro_precision': 0.9893743859554793,
          'macro_recall': 0.9892014261374393,
          'macro_f1': 0.9892074779226007,
          'n_samples': 2415,
          'n_errors': 26,
        },
        'benchmark': {
          'total_parameters': 1565006,
          'weights_only_mb': 6.098,
          'median_ms': 6.7427,
          'peak_cuda_memory_mb': 22.4502,
        },
      });

      expect(info.key, 'mobilenetv3_small');
      expect(info.status, ArtifactStatus.ok);
      expect(info.checkpointEpoch, 30);
      expect(info.metrics!.accuracy, closeTo(0.98923, 1e-5));
      expect(info.metrics!.nErrors, 26);
      expect(info.benchmark!.totalParameters, 1565006);
      expect(info.benchmark!.medianMs, closeTo(6.7427, 1e-9));
    });

    test('parses a missing model without metrics', () {
      final info = ModelInfo.fromJson({
        'key': 'resnet18',
        'display_name': 'ResNet-18',
        'status': 'missing',
        'source': 'PR #133',
        'note': 'Chờ bàn giao',
      });

      expect(info.status, ArtifactStatus.missing);
      expect(info.metrics, isNull);
      expect(info.benchmark, isNull);
      expect(info.note, 'Chờ bàn giao');
    });

    test('rejects an unknown status', () {
      expect(
        () => ModelInfo.fromJson({
          'key': 'vgg16',
          'display_name': 'VGG-16',
          'status': 'great',
          'source': 'x',
        }),
        throwsFormatException,
      );
    });

    test('rejects a ratio outside 0..1', () {
      expect(
        () => ModelMetrics.fromJson({
          'accuracy': 98.9,
          'macro_precision': 0.9,
          'macro_recall': 0.9,
          'macro_f1': 0.9,
          'n_samples': 2415,
          'n_errors': 26,
        }),
        throwsFormatException,
      );
    });
  });

  group('ModelPrediction.fromJson', () {
    test('parses top-k in order', () {
      final p = ModelPrediction.fromJson({
        'model_key': 'densenet121',
        'pred_id': 0,
        'char': 'あ',
        'romaji': 'a',
        'latency_ms': 41.2,
        'topk': [
          {'id': 0, 'char': 'あ', 'score': 0.91},
          {'id': 2, 'char': 'う', 'score': 0.05},
        ],
      });

      expect(p.modelKey, 'densenet121');
      expect(p.char, 'あ');
      expect(p.topk, hasLength(2));
      expect(p.topk.first.score, closeTo(0.91, 1e-9));
    });

    test('rejects a label id outside 0..45', () {
      expect(
        () => ModelPrediction.fromJson({
          'model_key': 'vgg16',
          'pred_id': 46,
          'char': '?',
          'romaji': '?',
          'latency_ms': 1.0,
          'topk': const [],
        }),
        throwsFormatException,
      );
    });
  });

  test('consensus is true only when every model agrees on top-1', () {
    ModelPrediction p(String key, int id) => ModelPrediction(
      modelKey: key,
      predId: id,
      char: 'x',
      romaji: 'x',
      latencyMs: 1,
      topk: const [],
    );

    expect(hasConsensus([p('a', 3), p('b', 3), p('c', 3)]), isTrue);
    expect(hasConsensus([p('a', 3), p('b', 4)]), isFalse);
    expect(hasConsensus(const []), isFalse);
  });
}
