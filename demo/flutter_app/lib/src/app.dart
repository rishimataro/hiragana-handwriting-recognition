/// Single-screen app: draw a kana and read it with every loaded model.
library;

import 'package:flutter/material.dart';

import 'data/api_client.dart';
import 'screens/draw_screen.dart';
import 'theme.dart';

class HiraganaDemoApp extends StatelessWidget {
  const HiraganaDemoApp({super.key, required this.api});

  final HiraganaApi api;

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Hiragana 46',
    debugShowCheckedModeBanner: false,
    theme: buildTheme(),
    home: Scaffold(
      body: SafeArea(child: DrawScreen(api: api)),
    ),
  );
}
