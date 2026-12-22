/// Draw one kana and read it with every model at once.
library;

import 'package:flutter/material.dart';

import '../data/api_client.dart';
import '../data/models.dart';
import '../theme.dart';
import '../widgets/ink_canvas.dart';

/// Display order and names; a key the server adds later still shows, under its raw key.
/// `_torchvision` keys are the library counterpart of the team's own model.
const _modelNames = {
  'densenet121': 'DenseNet-121',
  'densenet121_torchvision': 'DenseNet-121 · TorchVision',
  'resnet18': 'ResNet-18',
  'resnet18_torchvision': 'ResNet-18 · TorchVision',
  'mobilenetv3_small': 'MobileNetV3-Small',
  'mobilenetv3_small_torchvision': 'MobileNetV3-Small · TorchVision',
  'vgg16': 'VGG-16',
  'vgg16_torchvision': 'VGG-16 · TorchVision',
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
        _error = 'Vẽ một chữ trước khi nhận dạng';
      });
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final results = await widget.api.predict(await _ink.toPng());
      final order = _modelNames.keys.toList();
      results.sort(
        (a, b) =>
            order.indexOf(a.modelKey).compareTo(order.indexOf(b.modelKey)),
      );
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

  // shortcut: address lives in memory only, re-entered after app restart; persist if members complain.
  Future<void> _editServer() async {
    final field = TextEditingController(text: '${widget.api.baseUrl}');
    String? fieldError;
    final saved = await showDialog<Uri>(
      context: context,
      builder: (context) => StatefulBuilder(
        builder: (context, setDialog) => AlertDialog(
          title: const Text('Địa chỉ server'),
          content: TextField(
            controller: field,
            keyboardType: TextInputType.url,
            decoration: InputDecoration(
              hintText: 'http://<IP>:8000',
              errorText: fieldError,
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(context),
              child: const Text('Hủy'),
            ),
            FilledButton(
              onPressed: () {
                final uri = HiraganaApi.parseServerUrl(field.text);
                if (uri == null) {
                  setDialog(() => fieldError = 'Nhập dạng http://<IP>:8000');
                } else {
                  Navigator.pop(context, uri);
                }
              },
              child: const Text('Lưu'),
            ),
          ],
        ),
      ),
    );
    // No field.dispose(): the dialog's exit animation still reads it; GC reclaims it.
    if (saved != null) {
      setState(() {
        widget.api.baseUrl = saved;
        _error = null;
      });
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
            IconButton(
              tooltip: 'Địa chỉ server',
              onPressed: _editServer,
              icon: const Icon(Icons.dns_outlined, size: 18),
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
        final header = Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Viết một chữ Hiragana',
              style: Theme.of(context).textTheme.headlineSmall,
            ),
            const SizedBox(height: 8),
            Text(
              'Mọi model đang chạy trên server nhận cùng một ảnh. Server tiền xử lý đúng như lúc đánh giá trên tập test',
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ],
        );
        return SingleChildScrollView(
          padding: EdgeInsets.all(wide ? 32 : 20),
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 1280),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                header,
                const SizedBox(height: 24),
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

  String _name(String key) => _modelNames[key] ?? key;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    if (busy) {
      return const PaperCard(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Đang chạy các model',
              style: TextStyle(fontSize: 14, color: Palette.secondary),
            ),
            SizedBox(height: 12),
            LinearProgressIndicator(
              minHeight: 2,
              color: Palette.primary,
              backgroundColor: Palette.raised,
            ),
          ],
        ),
      );
    }
    if (error != null) {
      return PaperCard(
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Icon(Icons.error_outline, size: 18, color: Palette.negative),
            const SizedBox(width: 10),
            Expanded(
              child: Text(
                error!,
                style: text.bodyMedium!.copyWith(color: Palette.negative),
              ),
            ),
          ],
        ),
      );
    }
    final predictions = results;
    if (predictions == null) {
      return PaperCard(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Kết quả của từng model hiện ở đây', style: text.titleMedium),
            const SizedBox(height: 8),
            Text(
              'Mỗi thẻ cho chữ model đọc được, 5 khả năng cao nhất và thời gian chạy trên CPU của server',
              style: text.bodySmall,
            ),
          ],
        ),
      );
    }

    final agreed = hasConsensus(predictions);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Row(
          children: [
            if (agreed) ...[
              _Stamp(char: predictions.first.char),
              const SizedBox(width: 12),
            ],
            Expanded(
              child: Text(
                agreed
                    ? 'Cả ${predictions.length} model cùng đọc là ${predictions.first.char}'
                    : 'Các model đọc khác nhau',
                style: text.titleMedium,
                locale: kanaLocale,
              ),
            ),
          ],
        ),
        const SizedBox(height: 16),
        LayoutBuilder(
          builder: (context, box) {
            final columns = box.maxWidth >= 520 ? 2 : 1;
            final width = (box.maxWidth - 12 * (columns - 1)) / columns;
            return Wrap(
              spacing: 12,
              runSpacing: 12,
              children: [
                for (final p in predictions)
                  SizedBox(
                    width: width,
                    child: _PredictionCard(
                      name: _name(p.modelKey),
                      prediction: p,
                    ),
                  ),
                for (final key in _modelNames.keys)
                  if (predictions.every((p) => p.modelKey != key))
                    SizedBox(
                      width: width,
                      child: _EmptySlot(name: _name(key)),
                    ),
              ],
            );
          },
        ),
        const SizedBox(height: 12),
        Text(
          'Điểm là softmax, chưa hiệu chỉnh, không phải độ chính xác',
          style: text.labelSmall,
        ),
      ],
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

/// Keeps the place of a model whose checkpoint the server has not loaded.
class _EmptySlot extends StatelessWidget {
  const _EmptySlot({required this.name});

  final String name;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    return PaperCard(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            name,
            style: text.bodyMedium!.copyWith(fontWeight: FontWeight.w500),
          ),
          const SizedBox(height: 8),
          Text('Chưa có checkpoint trên server', style: text.bodySmall),
        ],
      ),
    );
  }
}

class _PredictionCard extends StatelessWidget {
  const _PredictionCard({required this.name, required this.prediction});

  final String name;
  final ModelPrediction prediction;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    return PaperCard(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  name,
                  style: text.bodyMedium!.copyWith(fontWeight: FontWeight.w500),
                ),
              ),
              Text(
                '${prediction.latencyMs.toStringAsFixed(1)} ms',
                style: text.labelSmall!.copyWith(fontFeatures: tabular),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Row(
            crossAxisAlignment: CrossAxisAlignment.baseline,
            textBaseline: TextBaseline.alphabetic,
            children: [
              Text(
                prediction.char,
                locale: kanaLocale,
                style: const TextStyle(
                  fontSize: 40,
                  height: 1.1,
                  color: Palette.primary,
                ),
              ),
              const SizedBox(width: 8),
              Text(prediction.romaji, style: text.bodySmall),
            ],
          ),
          const SizedBox(height: 12),
          for (final (i, t) in prediction.topk.indexed) ...[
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
      ),
    );
  }
}
