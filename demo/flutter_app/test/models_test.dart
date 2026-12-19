import 'package:flutter_test/flutter_test.dart';
import 'package:hiragana_demo/src/data/models.dart';

void main() {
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
