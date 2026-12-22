import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hiragana_demo/src/widgets/ink_canvas.dart';

void main() {
  testWidgets('drawing inside a scrolling page draws instead of scrolling', (
    tester,
  ) async {
    final ink = InkController();
    final scroll = ScrollController();
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SingleChildScrollView(
            controller: scroll,
            child: Column(
              children: [
                const SizedBox(height: 100),
                SizedBox(width: 300, child: InkCanvas(controller: ink)),
                const SizedBox(height: 1000),
              ],
            ),
          ),
        ),
      ),
    );

    // A downward-to-upward vertical stroke, delivered in small steps like a finger.
    final gesture = await tester.startGesture(
      tester.getCenter(find.byType(InkCanvas)),
    );
    for (var i = 0; i < 10; i++) {
      await gesture.moveBy(const Offset(0, -10));
    }
    await gesture.up();
    await tester.pumpAndSettle();

    expect(scroll.offset, 0);
    expect(ink.strokes, hasLength(1));
    // The stroke starts under the finger and keeps the whole movement.
    expect(ink.strokes.single.first.dy, closeTo(0.5, 0.01));
    expect(ink.strokes.single.last.dy, closeTo(0.5 - 100 / 300, 0.01));

    // Outside the canvas the page still scrolls.
    await tester.dragFrom(const Offset(150, 500), const Offset(0, -200));
    await tester.pumpAndSettle();
    expect(scroll.offset, greaterThan(0));
    expect(ink.strokes, hasLength(1));
  });
}
