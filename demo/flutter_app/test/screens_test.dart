import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hiragana_demo/src/app.dart';
import 'package:hiragana_demo/src/data/api_client.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

HiraganaApi apiReturning(http.Response response) => HiraganaApi(
  baseUrl: Uri.parse('http://localhost:8000'),
  client: MockClient((_) async => response),
);

Map<String, dynamic> pred(String key, int id, String char) => {
  'model_key': key,
  'pred_id': id,
  'char': char,
  'romaji': id == 0 ? 'a' : 'o',
  'latency_ms': 18.4,
  'topk': [
    {'id': id, 'char': char, 'score': 0.93},
  ],
};

Future<void> pumpApp(WidgetTester tester, HiraganaApi api) async {
  tester.view.physicalSize = const Size(1280, 900);
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(HiraganaDemoApp(api: api));
}

Future<void> drawStroke(WidgetTester tester) async {
  final canvas = find.byKey(const Key('ink-canvas'));
  final gesture = await tester.startGesture(tester.getCenter(canvas));
  await gesture.moveBy(const Offset(40, 30));
  await gesture.moveBy(const Offset(20, 40));
  await gesture.up();
  await tester.pump();
}

Future<void> recognize(WidgetTester tester) async {
  await tester.runAsync(() async {
    await tester.tap(find.text('Nhận dạng'));
    await Future<void>.delayed(const Duration(milliseconds: 200));
  });
  await tester.pumpAndSettle();
}

void main() {
  testWidgets('asks for a drawing before calling the server', (tester) async {
    var called = false;
    final api = HiraganaApi(
      baseUrl: Uri.parse('http://localhost:8000'),
      client: MockClient((_) async {
        called = true;
        return http.Response('{}', 200);
      }),
    );
    await pumpApp(tester, api);

    await tester.tap(find.text('Nhận dạng'));
    await tester.pump();

    expect(find.text('Hãy viết một chữ trước khi nhận dạng'), findsOneWidget);
    expect(called, isFalse);
  });

  testWidgets('groups each architecture in a dropdown', (tester) async {
    await pumpApp(
      tester,
      apiReturning(
        http.Response(
          jsonEncode({
            'predictions': [
              pred('vgg16', 0, 'あ'),
              pred('resnet18', 0, 'あ'),
              pred('densenet121', 0, 'あ'),
            ],
          }),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        ),
      ),
    );
    final names = ['ResNet-18', 'DenseNet-121', 'MobileNetV3-Small', 'VGG-16'];
    final tops = [for (final n in names) tester.getTopLeft(find.text(n)).dy];
    expect(tops, [...tops]..sort());
    expect(find.text('Model tự dựng'), findsNothing);

    await drawStroke(tester);
    await recognize(tester);

    expect(find.byKey(const Key('consensus-stamp')), findsOneWidget);
    expect(find.text('Kết quả: あ (a)'), findsOneWidget);
    await tester.tap(find.text('ResNet-18'));
    await tester.pumpAndSettle();
    expect(find.text('Model tự dựng'), findsOneWidget);
    expect(find.text('Model thư viện'), findsOneWidget);
    expect(find.textContaining('18.4 ms'), findsOneWidget);
    expect(find.text('Chưa khả dụng'), findsOneWidget);
  });

  testWidgets('shows disagreement without the stamp', (tester) async {
    await pumpApp(
      tester,
      apiReturning(
        http.Response(
          jsonEncode({
            'predictions': [pred('densenet121', 0, 'あ'), pred('vgg16', 4, 'お')],
          }),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        ),
      ),
    );

    await drawStroke(tester);
    await recognize(tester);

    expect(find.byKey(const Key('consensus-stamp')), findsNothing);
    expect(find.text('Các model cho kết quả khác nhau'), findsOneWidget);
  });

  testWidgets('shows the server error in place of results', (tester) async {
    await pumpApp(
      tester,
      apiReturning(
        http.Response(
          jsonEncode({'detail': 'Ảnh trống'}),
          422,
          headers: {'content-type': 'application/json; charset=utf-8'},
        ),
      ),
    );

    await drawStroke(tester);
    await recognize(tester);

    expect(find.text('Ảnh trống'), findsOneWidget);
  });
}
