/// Where every number comes from, so the comparison can be checked.
library;

import 'package:flutter/material.dart';

import '../data/models.dart';
import '../theme.dart';

class ProvenanceScreen extends StatelessWidget {
  const ProvenanceScreen({super.key, required this.report});

  final OfficialReport report;

  static const _status = {
    ArtifactStatus.ok: 'Đủ metrics và benchmark',
    ArtifactStatus.partial: 'Chỉ có metrics',
    ArtifactStatus.missing: 'Chưa bàn giao',
  };

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final mono = text.labelSmall!.copyWith(
      fontFamily: 'monospace',
      color: Palette.secondary,
    );

    Widget field(String label, String value, {bool code = false}) => Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SizedBox(width: 132, child: Text(label, style: text.bodySmall)),
          Expanded(
            child: SelectableText(value, style: code ? mono : text.bodyMedium),
          ),
        ],
      ),
    );

    return LayoutBuilder(
      builder: (context, box) {
        final wide = box.maxWidth >= 900;
        return SingleChildScrollView(
          padding: EdgeInsets.all(wide ? 32 : 20),
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 880),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text('Nguồn gốc số liệu', style: text.headlineSmall),
                const SizedBox(height: 8),
                Text(
                  'Mọi con số ở màn So sánh được chép từ artifacts đánh giá đóng băng, không tính lại trong app',
                  style: text.bodySmall,
                ),
                const SizedBox(height: 24),
                PaperCard(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text('Tập dữ liệu', style: text.titleMedium),
                      field('Phiên bản', report.datasetVersion),
                      field(
                        'Tập đánh giá',
                        '${report.split}, ${grouped(report.nSamples)} ảnh, 46 lớp',
                      ),
                      field('Split SHA-256', report.splitDigest, code: true),
                      field('Latency', report.benchmarkProtocol),
                    ],
                  ),
                ),
                const SizedBox(height: 16),
                for (final m in report.models) ...[
                  PaperCard(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Expanded(
                              child: Text(
                                m.displayName,
                                style: text.titleMedium,
                              ),
                            ),
                            Text(_status[m.status]!, style: text.labelSmall),
                          ],
                        ),
                        if (m.runId != null) field('Run', m.runId!, code: true),
                        if (m.checkpointEpoch != null)
                          field(
                            'Checkpoint',
                            'epoch ${m.checkpointEpoch}, chọn theo validation loss thấp nhất',
                          ),
                        field('Nguồn', m.source, code: true),
                        if (m.note != null) field('Ghi chú', m.note!),
                      ],
                    ),
                  ),
                  const SizedBox(height: 16),
                ],
                PaperCard(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text('Giới hạn của demo', style: text.titleMedium),
                      const SizedBox(height: 8),
                      Text(
                        'Điểm trên màn Vẽ là softmax chưa hiệu chỉnh của một ảnh, không dùng để so độ chính xác. '
                        'Chữ vẽ trên màn hình khác với ảnh quét ETL7 nên kết quả có thể kém hơn tập test. '
                        'App không chứa ảnh nào từ ETL7 vì bộ dữ liệu bị hạn chế phân phối lại.',
                        style: text.bodyMedium,
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}
