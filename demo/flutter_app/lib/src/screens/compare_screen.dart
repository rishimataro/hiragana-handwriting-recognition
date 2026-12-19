/// Frozen test-set comparison; never mixed with live demo scores.
library;

import 'package:flutter/material.dart';

import '../data/models.dart';
import '../theme.dart';

class CompareScreen extends StatelessWidget {
  const CompareScreen({super.key, required this.report});

  final OfficialReport report;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final scored = report.models.where((m) => m.metrics != null).toList();
    final benched = report.models.where((m) => m.benchmark != null).toList();
    ModelInfo best(List<ModelInfo> list, num Function(ModelInfo) by) =>
        list.reduce((a, b) => by(a) <= by(b) ? a : b);

    final mostAccurate = best(scored, (m) => -m.metrics!.accuracy);
    final smallest = best(benched, (m) => m.benchmark!.totalParameters);
    final fastest = best(benched, (m) => m.benchmark!.medianMs);

    return LayoutBuilder(
      builder: (context, box) {
        final wide = box.maxWidth >= 900;
        return SingleChildScrollView(
          padding: EdgeInsets.all(wide ? 32 : 20),
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 1280),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text('So sánh 4 model', style: text.headlineSmall),
                const SizedBox(height: 8),
                Text(
                  'Tập test ${grouped(report.nSamples)} ảnh của ${report.datasetVersion}. '
                  'Số liệu đã đóng băng, không thay đổi theo ảnh bạn vẽ',
                  style: text.bodySmall,
                ),
                const SizedBox(height: 24),
                Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  children: [
                    _Stat(
                      label: 'Accuracy cao nhất',
                      value: percent(mostAccurate.metrics!.accuracy),
                      who: mostAccurate.displayName,
                    ),
                    _Stat(
                      label: 'Ít tham số nhất',
                      value: grouped(smallest.benchmark!.totalParameters),
                      who: smallest.displayName,
                    ),
                    _Stat(
                      label: 'Nhanh nhất, T4 batch 32',
                      value:
                          '${fastest.benchmark!.medianMs.toStringAsFixed(2)} ms',
                      who: fastest.displayName,
                    ),
                  ],
                ),
                const SizedBox(height: 24),
                PaperCard(
                  padding: const EdgeInsets.all(24),
                  child: _ErrorChart(report: report),
                ),
                const SizedBox(height: 24),
                PaperCard(
                  padding: const EdgeInsets.fromLTRB(20, 16, 20, 16),
                  child: _MetricsTable(models: report.models),
                ),
                const SizedBox(height: 12),
                Text(
                  'Latency: ${report.benchmarkProtocol}',
                  style: text.labelSmall,
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}

class _Stat extends StatelessWidget {
  const _Stat({required this.label, required this.value, required this.who});

  final String label;
  final String value;
  final String who;

  @override
  Widget build(BuildContext context) => SizedBox(
    width: 232,
    child: PaperCard(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(label, style: Theme.of(context).textTheme.bodySmall),
          const SizedBox(height: 8),
          Text(
            value,
            style: const TextStyle(
              fontSize: 28,
              height: 1,
              fontWeight: FontWeight.w500,
              color: Palette.primary,
              fontFeatures: tabular,
            ),
          ),
          const SizedBox(height: 8),
          Text(who, style: Theme.of(context).textTheme.labelSmall),
        ],
      ),
    ),
  );
}

/// Errors out of the test set, from zero so the gaps keep their real size.
class _ErrorChart extends StatelessWidget {
  const _ErrorChart({required this.report});

  final OfficialReport report;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final counts = [
      for (final m in report.models)
        if (m.metrics != null) m.metrics!.nErrors,
    ];
    final fewest = counts.reduce((a, b) => a < b ? a : b);
    final scale = ((counts.reduce((a, b) => a > b ? a : b) / 10).ceil() * 10)
        .toDouble();

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          'Số ảnh nhận sai trên ${grouped(report.nSamples)}',
          style: text.titleMedium,
        ),
        const SizedBox(height: 4),
        Text('Ít hơn là tốt hơn. Thanh tính từ 0', style: text.bodySmall),
        const SizedBox(height: 20),
        for (final m in report.models) ...[
          SizedBox(
            height: 36,
            child: Row(
              children: [
                SizedBox(
                  width: 148,
                  child: Text(m.displayName, style: text.bodyMedium),
                ),
                Expanded(
                  child: m.metrics == null
                      ? Text('Chờ dữ liệu', style: text.labelSmall)
                      : LayoutBuilder(
                          builder: (context, box) {
                            final n = m.metrics!.nErrors;
                            return Row(
                              children: [
                                Container(
                                  width: box.maxWidth * 0.86 * n / scale,
                                  height: 16,
                                  decoration: BoxDecoration(
                                    color: n == fewest
                                        ? Palette.accent
                                        : Palette.guide,
                                    borderRadius: BorderRadius.circular(4),
                                  ),
                                ),
                                const SizedBox(width: 8),
                                Text(
                                  '$n',
                                  style: TextStyle(
                                    fontSize: 14,
                                    fontWeight: FontWeight.w500,
                                    fontFeatures: tabular,
                                    color: n == fewest
                                        ? Palette.accent
                                        : Palette.primary,
                                  ),
                                ),
                              ],
                            );
                          },
                        ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 4),
        ],
      ],
    );
  }
}

class _MetricsTable extends StatelessWidget {
  const _MetricsTable({required this.models});

  final List<ModelInfo> models;

  static const _columns = [
    'Model',
    'Accuracy',
    'Macro F1',
    'Precision',
    'Recall',
    'Lỗi',
    'Tham số',
    'Weights',
    'Latency',
  ];

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    Widget cell(String value, {bool head = false, bool first = false}) =>
        Padding(
          padding: const EdgeInsets.symmetric(vertical: 12, horizontal: 8),
          child: Text(
            value,
            textAlign: first ? TextAlign.left : TextAlign.right,
            style: (head ? text.labelSmall : text.bodyMedium)!.copyWith(
              fontFeatures: tabular,
            ),
          ),
        );

    List<String> values(ModelInfo m) {
      final x = m.metrics;
      final b = m.benchmark;
      String or(String? v) => v ?? '—';
      return [
        m.displayName,
        or(x == null ? null : percent(x.accuracy)),
        or(x == null ? null : percent(x.macroF1)),
        or(x == null ? null : percent(x.macroPrecision)),
        or(x == null ? null : percent(x.macroRecall)),
        or(x?.nErrors.toString()),
        or(b == null ? null : grouped(b.totalParameters)),
        or(b == null ? null : '${b.weightsOnlyMb.toStringAsFixed(1)} MB'),
        or(b == null ? null : '${b.medianMs.toStringAsFixed(2)} ms'),
      ];
    }

    final notes = [
      for (final m in models)
        if (m.note != null) '${m.displayName}: ${m.note}',
    ];

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        LayoutBuilder(
          builder: (context, box) => SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: SizedBox(
              width: box.maxWidth < 860 ? 860 : box.maxWidth,
              child: Table(
                columnWidths: const {0: FixedColumnWidth(164)},
                defaultColumnWidth: const FlexColumnWidth(),
                children: [
                  TableRow(
                    decoration: const BoxDecoration(
                      border: Border(
                        bottom: BorderSide(color: Palette.hairline),
                      ),
                    ),
                    children: [
                      for (final (i, c) in _columns.indexed)
                        cell(c, head: true, first: i == 0),
                    ],
                  ),
                  for (final m in models)
                    TableRow(
                      decoration: const BoxDecoration(
                        border: Border(
                          bottom: BorderSide(color: Palette.hairline),
                        ),
                      ),
                      children: [
                        for (final (i, v) in values(m).indexed)
                          cell(v, first: i == 0),
                      ],
                    ),
                ],
              ),
            ),
          ),
        ),
        if (notes.isNotEmpty) ...[
          const SizedBox(height: 12),
          for (final n in notes) Text(n, style: text.labelSmall),
        ],
      ],
    );
  }
}
