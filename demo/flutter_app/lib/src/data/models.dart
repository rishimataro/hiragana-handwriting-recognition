/// Response types for `POST /predict`.
library;

double _ratio(Map<String, dynamic> json, String key) {
  final value = (json[key] as num).toDouble();
  if (value < 0 || value > 1) {
    throw FormatException('$key must be a ratio in 0..1, got $value');
  }
  return value;
}

int _labelId(Object? value) {
  final id = value as int;
  if (id < 0 || id > 45) {
    throw FormatException('Label id must be in 0..45, got $id');
  }
  return id;
}

class TopK {
  const TopK({required this.id, required this.char, required this.score});

  factory TopK.fromJson(Map<String, dynamic> json) => TopK(
    id: _labelId(json['id']),
    char: json['char'] as String,
    score: _ratio(json, 'score'),
  );

  final int id;
  final String char;

  /// Softmax score; not a calibrated probability.
  final double score;
}

class ModelPrediction {
  const ModelPrediction({
    required this.modelKey,
    required this.predId,
    required this.char,
    required this.romaji,
    required this.latencyMs,
    required this.topk,
  });

  factory ModelPrediction.fromJson(Map<String, dynamic> json) =>
      ModelPrediction(
        modelKey: json['model_key'] as String,
        predId: _labelId(json['pred_id']),
        char: json['char'] as String,
        romaji: json['romaji'] as String,
        latencyMs: (json['latency_ms'] as num).toDouble(),
        topk: [
          for (final t in json['topk'] as List)
            TopK.fromJson(t as Map<String, dynamic>),
        ],
      );

  final String modelKey;
  final int predId;
  final String char;
  final String romaji;
  final double latencyMs;
  final List<TopK> topk;
}

bool hasConsensus(List<ModelPrediction> predictions) =>
    predictions.isNotEmpty &&
    predictions.every((p) => p.predId == predictions.first.predId);
