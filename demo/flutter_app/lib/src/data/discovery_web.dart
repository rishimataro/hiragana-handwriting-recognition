/// A browser cannot scan the network; the server runs on the machine that
/// serves the page.
library;

Future<Uri?> findServer() async =>
    Uri(scheme: 'http', host: Uri.base.host, port: 8000);
