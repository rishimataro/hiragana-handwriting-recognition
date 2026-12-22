/// Finds the inference server on the phone's own Wi-Fi, so nobody types an IP.
library;

import 'dart:convert';
import 'dart:io';

/// The server URL if [host] answers `/health` like our inference server.
Future<Uri?> probeServer(String host, {int port = 8000}) async {
  final client = HttpClient()..connectionTimeout = const Duration(seconds: 2);
  try {
    final base = Uri(scheme: 'http', host: host, port: port);
    final request = await client.getUrl(base.resolve('/health'));
    final response = await request.close().timeout(const Duration(seconds: 2));
    final body = jsonDecode(await response.transform(utf8.decoder).join());
    return body is Map && body['models'] is List ? base : null;
  } on Exception {
    return null; // nobody there, or something else is listening
  } finally {
    client.close(force: true);
  }
}

final _private = RegExp(r'^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)');

// shortcut: scans the /24 of each private address and takes the first answer;
// switch to mDNS if the network is larger or several servers share it.
Future<Uri?> findServer() async {
  final interfaces = await NetworkInterface.list(
    type: InternetAddressType.IPv4,
  );
  final hosts = <String>{
    for (final interface in interfaces)
      for (final own in interface.addresses)
        if (_private.hasMatch(own.address))
          for (var i = 1; i < 255; i++)
            '${own.address.substring(0, own.address.lastIndexOf('.'))}.$i',
  };
  final found = await Future.wait(hosts.map(probeServer));
  return found.nonNulls.firstOrNull;
}
