// Container-only wrapper: keep both projects' production configuration intact.
const upstream = require('./next.config.source.js');

module.exports = {
  ...upstream,
  allowedDevOrigins: [...(upstream.allowedDevOrigins || []), '127.0.0.1'],
  ...(process.env.VISITOR_PORTFOLIO === '1' ? {
    async redirects() {
      const original = upstream.redirects ? await upstream.redirects() : [];
      return [...original, {
        source: '/store/:path*',
        destination: 'http://127.0.0.1:3003/:path*',
        permanent: false,
      }];
    },
  } : {}),
};
