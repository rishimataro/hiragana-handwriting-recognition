/// Data contracts shared by the demo screens and the inference API.
///
/// Official numbers come from frozen `metrics.json` / `benchmark.json`
/// artifacts; live predictions come from `POST /predict`. The two are kept
/// in separate types so the UI cannot present a live score as test accuracy.
library;

enum ArtifactStatus { ok, partial, missing }

ArtifactStatus _parseStatus(Object? value) => switch (value) {
  'ok' => ArtifactStatus.ok,
  'partial' => ArtifactStatus.partial,
  'missing' => ArtifactStatus.missing,
  _ => throw FormatException('Unknown artifact status: $value'),
};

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

class ModelMetrics {
  const ModelMetrics({
    required this.accuracy,
    required this.macroPrecision,
    required this.macroRecall,
    required this.macroF1,
    required this.nSamples,
    required this.nErrors,
  });

  factory ModelMetrics.fromJson(Map<String, dynamic> json) => ModelMetrics(
    accuracy: _ratio(json, 'accuracy'),
    macroPrecision: _ratio(json, 'macro_precision'),
    macroRecall: _ratio(json, 'macro_recall'),
    macroF1: _ratio(json, 'macro_f1'),
    nSamples: json['n_samples'] as int,
    nErrors: json['n_errors'] as int,
  );

  final double accuracy;
  final double macroPrecision;
  final double macroRecall;
  final double macroF1;
  final int nSamples;
  final int nErrors;
}

class ModelBenchmark {
  const ModelBenchmark({
    required this.totalParameters,
    required this.weightsOnlyMb,
    required this.medianMs,
    required this.peakCudaMemoryMb,
  });

  factory ModelBenchmark.fromJson(Map<String, dynamic> json) => ModelBenchmark(
    totalParameters: json['total_parameters'] as int,
    weightsOnlyMb: (json['weights_only_mb'] as num).toDouble(),
    medianMs: (json['median_ms'] as num).toDouble(),
    peakCudaMemoryMb: (json['peak_cuda_memory_mb'] as num).toDouble(),
  );

  final int totalParameters;
  final double weightsOnlyMb;
  final double medianMs;
  final double peakCudaMemoryMb;
}

class ModelInfo {
  const ModelInfo({
    required this.key,
    required this.displayName,
    required this.status,
    required this.source,
    this.runId,
    this.checkpointEpoch,
    this.note,
    this.metrics,
    this.benchmark,
  });

  factory ModelInfo.fromJson(Map<String, dynamic> json) {
    final metrics = json['metrics'] as Map<String, dynamic>?;
    final benchmark = json['benchmark'] as Map<String, dynamic>?;
    return ModelInfo(
      key: json['key'] as String,
      displayName: json['display_name'] as String,
      status: _parseStatus(json['status']),
      source: json['source'] as String,
      runId: json['run_id'] as String?,
      checkpointEpoch: json['checkpoint_epoch'] as int?,
      note: json['note'] as String?,
      metrics: metrics == null ? null : ModelMetrics.fromJson(metrics),
      benchmark: benchmark == null ? null : ModelBenchmark.fromJson(benchmark),
    );
  }

  final String key;
  final String displayName;
  final ArtifactStatus status;
  final String source;
  final String? runId;
  final int? checkpointEpoch;
  final String? note;
  final ModelMetrics? metrics;
  final ModelBenchmark? benchmark;
}

/// Frozen comparison bundled with the app (`assets/metrics/official_metrics.json`).
class OfficialReport {
  const OfficialReport({
    required this.datasetVersion,
    required this.split,
    required this.nSamples,
    required this.splitDigest,
    required this.benchmarkProtocol,
    required this.models,
  });

  factory OfficialReport.fromJson(Map<String, dynamic> json) => OfficialReport(
    datasetVersion: json['dataset_version'] as String,
    split: json['split'] as String,
    nSamples: json['n_samples'] as int,
    splitDigest: json['split_digest_sha256'] as String,
    benchmarkProtocol: json['benchmark_protocol'] as String,
    models: [
      for (final m in json['models'] as List)
        ModelInfo.fromJson(m as Map<String, dynamic>),
    ],
  );

  final String datasetVersion;
  final String split;
  final int nSamples;
  final String splitDigest;
  final String benchmarkProtocol;
  final List<ModelInfo> models;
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
