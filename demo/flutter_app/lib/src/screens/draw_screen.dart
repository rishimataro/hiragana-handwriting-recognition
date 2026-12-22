/// Draw one kana and read it with every model at once.
library;

import 'package:flutter/material.dart';

import '../data/api_client.dart';
import '../data/models.dart';
import '../theme.dart';
import '../widgets/ink_canvas.dart';

/// One dropdown per architecture; each holds the team's model and the library one.
const _families = {
  'ResNet-18': ['resnet18', 'resnet18_torchvision'],
  'DenseNet-121': ['densenet121', 'densenet121_torchvision'],
  'MobileNetV3-Small': ['mobilenetv3_small', 'mobilenetv3_small_torchvision'],
  'VGG-16': ['vgg16', 'vgg16_torchvision'],
};

class DrawScreen extends StatefulWidget {
  const DrawScreen({super.key, required this.api});

  final HiraganaApi api;

  @override
  State<DrawScreen> createState() => _DrawScreenState();
}

class _DrawScreenState extends State<DrawScreen> {
  final _ink = InkController();
  List<ModelPrediction>? _results;
  String? _error;
  bool _busy = false;

  @override
  void dispose() {
    _ink.dispose();
    super.dispose();
  }

  Future<void> _recognize() async {
    if (_ink.isEmpty) {
      setState(() {
        _results = null;
        _error = 'Hãy viết một chữ trước khi nhận dạng';
      });
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final results = await widget.api.predict(await _ink.toPng());
      setState(() => _results = results);
    } on ApiException catch (e) {
      setState(() {
        _results = null;
        _error = e.message;
      });
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  void _clear() {
    _ink.clear();
    setState(() {
      _results = null;
      _error = null;
    });
  }

  @override
  Widget build(BuildContext context) {
    final drawing = Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        InkCanvas(controller: _ink),
        const SizedBox(height: 12),
        Row(
          children: [
            IconButton(
              tooltip: 'Hoàn tác nét cuối',
              onPressed: _ink.undo,
              icon: const Icon(Icons.undo, size: 18),
            ),
            IconButton(
              tooltip: 'Xóa',
              onPressed: _clear,
              icon: const Icon(Icons.delete_outline, size: 18),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: FilledButton(
                onPressed: _busy ? null : _recognize,
                child: const Text('Nhận dạng'),
              ),
            ),
          ],
        ),
      ],
    );

    final results = _ResultsPanel(
      busy: _busy,
      error: _error,
      results: _results,
    );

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
                if (wide)
                  Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      SizedBox(width: 420, child: drawing),
                      const SizedBox(width: 32),
                      Expanded(child: results),
                    ],
                  )
                else ...[
                  ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 420),
                    child: drawing,
                  ),
                  const SizedBox(height: 24),
                  results,
                ],
              ],
            ),
          ),
        );
      },
    );
  }
}

class _ResultsPanel extends StatelessWidget {
  const _ResultsPanel({
    required this.busy,
    required this.error,
    required this.results,
  });

  final bool busy;
  final String? error;
  final List<ModelPrediction>? results;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final predictions = results ?? const <ModelPrediction>[];
    final byKey = {for (final p in predictions) p.modelKey: p};
    final agreed = hasConsensus(predictions);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (busy)
          const Padding(
            padding: EdgeInsets.only(bottom: 16),
            child: LinearProgressIndicator(
              minHeight: 2,
              color: Palette.primary,
              backgroundColor: Palette.raised,
              semanticsLabel: 'Đang nhận dạng',
            ),
          )
        else if (error != null)
          Padding(
            padding: const EdgeInsets.only(bottom: 16),
            child: PaperCard(
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Icon(
                    Icons.error_outline,
                    size: 18,
                    color: Palette.negative,
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      error!,
                      style: text.bodyMedium!.copyWith(color: Palette.negative),
                    ),
                  ),
                ],
              ),
            ),
          )
        else if (predictions.isNotEmpty)
          Padding(
            padding: const EdgeInsets.only(bottom: 16),
            child: Row(
              children: [
                if (agreed) ...[
                  _Stamp(char: predictions.first.char),
                  const SizedBox(width: 12),
                ],
                Expanded(
                  child: Text(
                    agreed
                        ? 'Kết quả: ${predictions.first.char} (${predictions.first.romaji})'
                        : 'Các model cho kết quả khác nhau',
                    style: text.titleMedium,
                    locale: kanaLocale,
                  ),
                ),
              ],
            ),
          ),
        for (final MapEntry(key: family, value: variants) in _families.entries)
          Padding(
            padding: const EdgeInsets.only(bottom: 8),
            child: _FamilyTile(
              name: family,
              variants: variants,
              predictions: byKey,
              answered: predictions.isNotEmpty,
            ),
          ),
        if (predictions.isNotEmpty)
          Text(
            'Phần trăm bên cạnh mỗi chữ là mức tin cậy của model',
            style: text.labelSmall,
          ),
      ],
    );
  }
}

/// One dropdown per architecture: the team's model and the library one.
class _FamilyTile extends StatelessWidget {
  const _FamilyTile({
    required this.name,
    required this.variants,
    required this.predictions,
    required this.answered,
  });

  final String name;
  final List<String> variants;
  final Map<String, ModelPrediction> predictions;
  final bool answered;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final read = {
      for (final v in variants)
        if (predictions[v] case final p?) p.char,
    };
    return Material(
      color: Palette.card,
      clipBehavior: Clip.antiAlias,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(12),
        side: const BorderSide(color: Palette.hairline),
      ),
      child: ExpansionTile(
        shape: const Border(),
        collapsedShape: const Border(),
        tilePadding: const EdgeInsets.symmetric(horizontal: 16),
        childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
        expandedCrossAxisAlignment: CrossAxisAlignment.stretch,
        title: Row(
          children: [
            Expanded(
              child: Text(
                name,
                style: text.bodyMedium!.copyWith(fontWeight: FontWeight.w500),
              ),
            ),
            if (answered)
              Text(
                read.isEmpty ? '–' : read.join(' · '),
                locale: kanaLocale,
                style: const TextStyle(fontSize: 22, color: Palette.primary),
              ),
          ],
        ),
        children: [
          for (final v in variants) ...[
            const Divider(),
            const SizedBox(height: 12),
            _VariantView(
              library: v.endsWith('_torchvision'),
              prediction: predictions[v],
              answered: answered,
            ),
            const SizedBox(height: 4),
          ],
        ],
      ),
    );
  }
}

/// Vermilion seal; appears only when every model agrees.
class _Stamp extends StatelessWidget {
  const _Stamp({required this.char});

  final String char;

  @override
  Widget build(BuildContext context) => Container(
    key: const Key('consensus-stamp'),
    width: 40,
    height: 40,
    alignment: Alignment.center,
    decoration: BoxDecoration(
      color: Palette.accentWash,
      borderRadius: BorderRadius.circular(6),
      border: Border.all(color: Palette.accent, width: 2),
    ),
    child: Text(
      char,
      locale: kanaLocale,
      style: const TextStyle(
        fontSize: 22,
        height: 1,
        color: Palette.accent,
        fontWeight: FontWeight.w600,
      ),
    ),
  );
}

class _VariantView extends StatelessWidget {
  const _VariantView({
    required this.library,
    required this.prediction,
    required this.answered,
  });

  final bool library;
  final ModelPrediction? prediction;
  final bool answered;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final p = prediction;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          library ? 'Model thư viện' : 'Model tự dựng',
          style: text.bodyMedium!.copyWith(fontWeight: FontWeight.w500),
        ),
        if (answered && p == null) ...[
          const SizedBox(height: 8),
          Text('Chưa khả dụng', style: text.labelSmall),
        ],
        if (p != null) ...[
          const SizedBox(height: 8),
          Row(
            crossAxisAlignment: CrossAxisAlignment.baseline,
            textBaseline: TextBaseline.alphabetic,
            children: [
              Text(
                p.char,
                locale: kanaLocale,
                style: const TextStyle(
                  fontSize: 40,
                  height: 1.1,
                  color: Palette.primary,
                ),
              ),
              const SizedBox(width: 8),
              Expanded(child: Text(p.romaji, style: text.bodySmall)),
              Text(
                '${p.latencyMs.toStringAsFixed(1)} ms',
                style: text.labelSmall!.copyWith(fontFeatures: tabular),
              ),
            ],
          ),
          const SizedBox(height: 8),
          for (final (i, t) in p.topk.indexed) ...[
            if (i > 0) const SizedBox(height: 4),
            Row(
              children: [
                SizedBox(
                  width: 20,
                  child: Text(
                    t.char,
                    locale: kanaLocale,
                    style: text.bodyMedium,
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(2),
                    child: LinearProgressIndicator(
                      value: t.score,
                      minHeight: 4,
                      color: i == 0 ? Palette.primary : Palette.muted,
                      backgroundColor: Palette.raised,
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                SizedBox(
                  width: 48,
                  child: Text(
                    '${(t.score * 100).toStringAsFixed(1)}%',
                    textAlign: TextAlign.right,
                    style: text.labelSmall!.copyWith(fontFeatures: tabular),
                  ),
                ),
              ],
            ),
          ],
        ],
      ],
    );
  }
}
