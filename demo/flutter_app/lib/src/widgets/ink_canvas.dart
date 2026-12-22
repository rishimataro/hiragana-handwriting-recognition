/// Practice-paper square with cross guides; records strokes and exports PNG.
library;

import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';

import '../theme.dart';

class InkController extends ChangeNotifier {
  final List<List<Offset>> _strokes = [];

  /// Strokes in unit coordinates (0..1) so export is independent of widget size.
  List<List<Offset>> get strokes => List.unmodifiable(_strokes);
  bool get isEmpty => _strokes.isEmpty;

  void begin(Offset p) {
    _strokes.add([p]);
    notifyListeners();
  }

  void extend(Offset p) {
    if (_strokes.isEmpty) return;
    _strokes.last.add(p);
    notifyListeners();
  }

  void undo() {
    if (_strokes.isEmpty) return;
    _strokes.removeLast();
    notifyListeners();
  }

  void clear() {
    _strokes.clear();
    notifyListeners();
  }

  /// Dark ink on white; DATA-04 on the server normalizes polarity and crops.
  Future<Uint8List> toPng({int size = 256}) async {
    final recorder = ui.PictureRecorder();
    final canvas = Canvas(recorder);
    final s = size.toDouble();
    canvas.drawRect(Rect.fromLTWH(0, 0, s, s), Paint()..color = Colors.white);
    _paintStrokes(canvas, _strokes, s, Palette.primary);
    final image = await recorder.endRecording().toImage(size, size);
    final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    return bytes!.buffer.asUint8List();
  }
}

void _paintStrokes(
  Canvas canvas,
  List<List<Offset>> strokes,
  double side,
  Color color,
) {
  final paint = Paint()
    ..color = color
    ..strokeWidth = side * 0.045
    ..strokeCap = StrokeCap.round
    ..strokeJoin = StrokeJoin.round
    ..style = PaintingStyle.stroke;
  for (final stroke in strokes) {
    if (stroke.length == 1) {
      canvas.drawCircle(
        stroke.first * side,
        paint.strokeWidth / 2,
        paint..style = PaintingStyle.fill,
      );
      paint.style = PaintingStyle.stroke;
      continue;
    }
    final path = Path()..moveTo(stroke.first.dx * side, stroke.first.dy * side);
    for (final p in stroke.skip(1)) {
      path.lineTo(p.dx * side, p.dy * side);
    }
    canvas.drawPath(path, paint);
  }
}

/// Takes the finger as soon as it lands, so the page behind never scrolls instead.
class _DrawRecognizer extends PanGestureRecognizer {
  @override
  void addAllowedPointer(PointerDownEvent event) {
    super.addAllowedPointer(event);
    resolve(GestureDisposition.accepted);
  }
}

class InkCanvas extends StatelessWidget {
  const InkCanvas({super.key, required this.controller});

  final InkController controller;

  @override
  Widget build(BuildContext context) => AspectRatio(
    aspectRatio: 1,
    child: LayoutBuilder(
      builder: (context, box) {
        final side = box.maxWidth;
        Offset unit(Offset local) => Offset(
          (local.dx / side).clamp(0.0, 1.0),
          (local.dy / side).clamp(0.0, 1.0),
        );
        return Semantics(
          label: 'Ô vẽ chữ',
          child: RawGestureDetector(
            key: const Key('ink-canvas'),
            behavior: HitTestBehavior.opaque,
            gestures: {
              _DrawRecognizer:
                  GestureRecognizerFactoryWithHandlers<_DrawRecognizer>(
                    _DrawRecognizer.new,
                    (r) => r
                      ..dragStartBehavior = DragStartBehavior.down
                      ..onStart = ((d) =>
                          controller.begin(unit(d.localPosition)))
                      ..onUpdate = ((d) =>
                          controller.extend(unit(d.localPosition))),
                  ),
            },
            child: DecoratedBox(
              decoration: BoxDecoration(
                color: Palette.card,
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: Palette.hairline),
              ),
              child: ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: ListenableBuilder(
                  listenable: controller,
                  builder: (context, _) => CustomPaint(
                    size: Size.square(side),
                    painter: _PaperPainter(controller.strokes),
                  ),
                ),
              ),
            ),
          ),
        );
      },
    ),
  );
}

class _PaperPainter extends CustomPainter {
  _PaperPainter(this.strokes);

  final List<List<Offset>> strokes;

  @override
  void paint(Canvas canvas, Size size) {
    final side = size.width;
    final guide = Paint()
      ..color = Palette.guide
      ..strokeWidth = 1;
    const dash = 6.0;
    for (var t = 0.0; t < side; t += dash * 2) {
      canvas
        ..drawLine(Offset(side / 2, t), Offset(side / 2, t + dash), guide)
        ..drawLine(Offset(t, side / 2), Offset(t + dash, side / 2), guide);
    }
    _paintStrokes(canvas, strokes, side, Palette.primary);
  }

  @override
  bool shouldRepaint(_PaperPainter old) => true;
}
