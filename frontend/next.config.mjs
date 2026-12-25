/** In development the API runs on :8000; on Vercel the routing lives in vercel.json. */
const config = {
  async redirects() {
    return [
      { source: "/queue", destination: "/cases", permanent: false },
      { source: "/score", destination: "/model/score", permanent: false },
    ];
  },
  async rewrites() {
    return process.env.NODE_ENV === "development"
      ? [{ source: "/api/:path*", destination: "http://127.0.0.1:8000/api/:path*" }]
      : [];
  },
};
export default config;
