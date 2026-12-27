#include "align_marker.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace arucotrack {
namespace {

using Quad = std::array<Point2, 4>;

constexpr int kTexelsPerCell = 8;
// White margin assumed around the black square, in cells; the ArUco standard asks for one.
constexpr double kMargin = 1;
// How far around the black square the image is compared, and how finely.
constexpr double kCompared = 0.75;
constexpr int kSamplesPerCell = 3;
// Both the pattern and the image are smoothed by this many cells, so that samples this far
// apart miss nothing and the fit finds its way from further off.
constexpr double kSmoothing = 0.2;

// The coarse search looks at an image with this many pixels per cell.
constexpr int kCoarsePerCell = 4;
constexpr std::size_t kStarts = 3;  // how many of its best places are refined
constexpr int kMaxSteps = 15;

// What a fit must reach to count as the marker: correlation with the smeared pattern, and
// contrast relative to the marker's when it was last decoded.
constexpr double kMinCorrelation = 0.85;
// A fit this good needs no comparison with others.
constexpr double kGoodCorrelation = 0.93;
constexpr double kMinContrast = 0.55, kMaxContrast = 1.6;
// An exposure is no longer than a frame, so a smear is no longer than the marker's move from one
// frame to the next, or than twice that when it starts from rest, as frames show it halfway
// through their exposures. This many cells more allow for errors.
constexpr double kBlurPerMove = 2, kBlurSlack = 0.75;

double norm(const Point2& p) { return std::hypot(p.x, p.y); }

// The longest smear of a marker that moved this far since it was last seen and was expected to
// move that far, all in cells. One that turns back may hardly move but is smeared all the same.
double longestBlur(const Point2& moved, const Point2& expected) {
    return kBlurSlack + kBlurPerMove * std::max(norm(moved), norm(expected));
}

double meanSide(const Quad& q) {
    double sum = 0;
    for (int k = 0; k < 4; ++k) sum += std::hypot(q[k].x - q[(k + 1) % 4].x, q[k].y - q[(k + 1) % 4].y);
    return sum / 4;
}

Point2 middle(const Quad& q) {
    return {(q[0].x + q[1].x + q[2].x + q[3].x) / 4, (q[0].y + q[1].y + q[2].y + q[3].y) / 4};
}

// The affine map from cells to pixels closest to the corners: its linear part.
cv::Matx22d linearPart(const Quad& q, double cells) {
    const double s = 1 / (2 * cells);
    return {s * (q[1].x + q[2].x - q[0].x - q[3].x), s * (q[2].x + q[3].x - q[0].x - q[1].x),
            s * (q[1].y + q[2].y - q[0].y - q[3].y), s * (q[2].y + q[3].y - q[0].y - q[1].y)};
}

Point2 times(const cv::Matx22d& m, const Point2& p) {
    return {m(0, 0) * p.x + m(0, 1) * p.y, m(1, 0) * p.x + m(1, 1) * p.y};
}

cv::Matx33d homography(const Quad& q, double cells) {
    const float c = static_cast<float>(cells);
    const cv::Point2f from[] = {{0, 0}, {c, 0}, {c, c}, {0, c}};
    cv::Point2f to[4];
    for (int k = 0; k < 4; ++k) to[k] = {static_cast<float>(q[k].x), static_cast<float>(q[k].y)};
    return cv::getPerspectiveTransform(from, to);
}

// Bilinear sample at a position in pixels; false outside the image.
template <typename T>
bool sample(const cv::Mat& image, double x, double y, T& out) {
    if (!(x >= 0 && y >= 0 && x < image.cols - 1 && y < image.rows - 1)) return false;
    const int col = static_cast<int>(x), row = static_cast<int>(y);
    const float fx = static_cast<float>(x - col), fy = static_cast<float>(y - row);
    const T *a = image.ptr<T>(row) + col, *b = image.ptr<T>(row + 1) + col;
    out = (a[0] * (1 - fx) + a[1] * fx) * (1 - fy) + (b[0] * (1 - fx) + b[1] * fx) * fy;
    return true;
}

// The pattern smeared over `blur` cells, at a point in cells.
struct Smeared {
    double value = 0;
    double byBlurX = 0, byBlurY = 0;  // its derivatives by the blur
    double known = 0;  // the share of the smear on the marker or its margin, not beyond
};

Smeared smeared(const MarkerPattern& pattern, double x, double y, const Point2& blur) {
    const int n = std::clamp(static_cast<int>(std::ceil(norm(blur) * 2)) + 1, 2, 24);
    Smeared sum;
    for (int i = 0; i < n; ++i) {
        const double s = (i + 0.5) / n - 0.5;
        cv::Vec3f v;
        if (!sample(pattern.value, (x + s * blur.x + kMargin) * kTexelsPerCell - 0.5,
                    (y + s * blur.y + kMargin) * kTexelsPerCell - 0.5, v)) {
            sum.value += 1;
            continue;
        }
        sum.value += v[0];
        sum.byBlurX += s * v[1];
        sum.byBlurY += s * v[2];
        sum.known += 1;
    }
    return {sum.value / n, sum.byBlurX / n, sum.byBlurY / n, sum.known / n};
}

struct Fit {
    Quad corners;
    Point2 blur;  // in cells
    double correlation = 0, contrast = 0;
};

// Least-squares fit of the corners, blur and brightness, by Levenberg-Marquardt steps from a
// starting place. The image is `image`, CV_32FC3: brightness and its slopes, with its top left
// pixel at `origin`.
std::optional<Fit> refineFit(const cv::Mat& image, const Point2& origin, const MarkerPattern& pattern,
                             const Quad& start, const Point2& startBlur, double contrast) {
    using Vector = cv::Matx<double, 12, 1>;  // corners' x and y, blur x and y, contrast, black
    using Matrix = cv::Matx<double, 12, 12>;
    // Pixels are taken to be off by this share of the contrast, and neighbouring samples to say
    // much the same, so that the shape stays near the last one where the image says little.
    constexpr double kNoise = 0.1, kSamplesPerFact = 4.5, kShapeChange = 0.05, kOutlier = 0.2;
    const double cells = pattern.cells;
    const double shapeWeight = 1 / std::pow(kShapeChange * meanSide(start), 2);
    const int samples = static_cast<int>((cells + 2 * kCompared) * kSamplesPerCell);

    struct Evaluation {
        Matrix normal = Matrix::zeros();
        Vector gradient = Vector::zeros();
        double cost = 0, correlation = 0;
        bool valid = false;
    };
    const auto evaluate = [&](const Vector& p) {
        Evaluation e;
        Quad q;
        for (int k = 0; k < 4; ++k) q[k] = {p(2 * k), p(2 * k + 1)};
        const cv::Matx33d h = homography(q, cells);
        double w1 = 0, wi = 0, wt = 0, wii = 0, wtt = 0, wit = 0, possible = 0;
        for (int row = 0; row < samples; ++row)
            for (int col = 0; col < samples; ++col) {
                const double x = (col + 0.5) / kSamplesPerCell - kCompared;
                const double y = (row + 0.5) / kSamplesPerCell - kCompared;
                const Smeared t = smeared(pattern, x, y, {p(8), p(9)});
                // Whatever lies beyond the margin is not known, so it must not count.
                const double known = std::pow(t.known, 4);
                if (known < 0.05) continue;
                possible += known;
                const double z = h(2, 0) * x + h(2, 1) * y + h(2, 2);
                cv::Vec3f v;
                if (!(z > 1e-9) ||
                    !sample(image, (h(0, 0) * x + h(0, 1) * y + h(0, 2)) / z - origin.x,
                            (h(1, 0) * x + h(1, 1) * y + h(1, 2)) / z - origin.y, v))
                    continue;
                w1 += known;
                wi += known * v[0];
                wt += known * t.value;
                wii += known * v[0] * v[0];
                wtt += known * t.value * t.value;
                wit += known * v[0] * t.value;

                const double r = v[0] - p(10) * t.value - p(11);
                const double limit = kOutlier * contrast, away = std::abs(r);
                const double weight = known * (away > limit ? limit / away : 1);
                e.cost += known * (away > limit ? limit * (2 * away - limit) : r * r);
                // The corners move a point about as bilinear interpolation between them does.
                const double a = x / cells, b = y / cells;
                const double share[] = {(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b};
                double j[12];
                for (int k = 0; k < 4; ++k) {
                    j[2 * k] = share[k] * v[1];
                    j[2 * k + 1] = share[k] * v[2];
                }
                j[8] = -p(10) * t.byBlurX;
                j[9] = -p(10) * t.byBlurY;
                j[10] = -t.value;
                j[11] = -1;
                for (int m = 0; m < 12; ++m) {
                    e.gradient(m) += weight * j[m] * r;
                    for (int n = 0; n <= m; ++n) e.normal(m, n) += weight * j[m] * j[n];
                }
            }
        if (possible <= 0 || w1 < 0.7 * possible || possible < 4 * kSamplesPerCell * kSamplesPerCell)
            return e;
        const double varI = wii - wi * wi / w1, varT = wtt - wt * wt / w1;
        if (varI <= 0 || varT <= 0) return e;
        e.correlation = (wit - wi * wt / w1) / std::sqrt(varI * varT);
        const double scale = 1 / (std::pow(kNoise * contrast, 2) * kSamplesPerFact);
        e.cost *= scale;
        e.gradient *= scale;
        e.normal *= scale;

        // The shape changes little between frames; only the place is free.
        for (int axis = 0; axis < 2; ++axis) {
            double change[4], mean = 0;
            for (int k = 0; k < 4; ++k) {
                change[k] = p(2 * k + axis) - (axis == 0 ? start[k].x : start[k].y);
                mean += change[k] / 4;
            }
            for (int k = 0; k < 4; ++k) {
                e.cost += shapeWeight * std::pow(change[k] - mean, 2);
                e.gradient(2 * k + axis) += shapeWeight * (change[k] - mean);
                for (int n = 0; n <= k; ++n)
                    e.normal(2 * k + axis, 2 * n + axis) += shapeWeight * ((k == n) - 0.25);
            }
        }
        for (int m = 0; m < 12; ++m)
            for (int n = m + 1; n < 12; ++n) e.normal(m, n) = e.normal(n, m);
        e.valid = true;
        return e;
    };

    Vector p;
    for (int k = 0; k < 4; ++k) {
        p(2 * k) = start[k].x;
        p(2 * k + 1) = start[k].y;
    }
    p(8) = startBlur.x;
    p(9) = startBlur.y;
    p(10) = contrast;
    // Black starts so that the middle of the marker has the right brightness on average.
    {
        const cv::Matx33d h = homography(start, cells);
        double sum = 0;
        int count = 0;
        for (int row = 0; row < pattern.cells; ++row)
            for (int col = 0; col < pattern.cells; ++col) {
                const double x = col + 0.5, y = row + 0.5;
                const double z = h(2, 0) * x + h(2, 1) * y + h(2, 2);
                cv::Vec3f v;
                if (!sample(image, (h(0, 0) * x + h(0, 1) * y + h(0, 2)) / z - origin.x,
                            (h(1, 0) * x + h(1, 1) * y + h(1, 2)) / z - origin.y, v))
                    continue;
                sum += v[0] - contrast * smeared(pattern, x, y, startBlur).value;
                ++count;
            }
        if (count == 0) return std::nullopt;
        p(11) = sum / count;
    }

    Evaluation now = evaluate(p);
    if (!now.valid) return std::nullopt;
    double damping = 1e-3;
    for (int step = 0; step < kMaxSteps; ++step) {
        Matrix damped = now.normal;
        for (int m = 0; m < 12; ++m) damped(m, m) += damping * now.normal(m, m) + 1e-9;
        const Vector change = damped.solve(-now.gradient, cv::DECOMP_CHOLESKY);
        const Vector next = p + change;
        const Evaluation then = evaluate(next);
        if (!then.valid || !(then.cost < now.cost)) {
            damping *= 10;
            if (damping > 1e3) break;
            continue;
        }
        const bool settled = now.cost - then.cost < 1e-3 * now.cost;
        p = next;
        now = then;
        damping = std::max(damping / 10, 1e-6);
        if (settled) break;
    }
    Fit fit;
    for (int k = 0; k < 4; ++k) fit.corners[k] = {p(2 * k), p(2 * k + 1)};
    fit.blur = {p(8), p(9)};
    fit.contrast = p(10);
    fit.correlation = now.correlation;
    return fit;
}

}  // namespace

MarkerPattern::MarkerPattern(const cv::aruco::Dictionary& dictionary, int id)
    : cells(dictionary.markerSize + 2) {
    cv::Mat bits, framed;
    dictionary.generateImageMarker(id, cells * kTexelsPerCell, bits, 1);
    const int margin = static_cast<int>(kMargin * kTexelsPerCell);
    cv::copyMakeBorder(bits, framed, margin, margin, margin, margin, cv::BORDER_CONSTANT, 255);
    framed.convertTo(framed, CV_32F, 1.0 / 255);
    cv::GaussianBlur(framed, framed, {}, kSmoothing * kTexelsPerCell, 0, cv::BORDER_REPLICATE);
    cv::Mat dx, dy;  // per cell
    cv::Sobel(framed, dx, CV_32F, 1, 0, 3, kTexelsPerCell / 8.0, 0, cv::BORDER_REPLICATE);
    cv::Sobel(framed, dy, CV_32F, 0, 1, 3, kTexelsPerCell / 8.0, 0, cv::BORDER_REPLICATE);
    cv::merge(std::vector<cv::Mat>{framed, dx, dy}, value);
}

double markerContrast(const cv::Mat& gray, const MarkerPattern& pattern, const Quad& corners) {
    const cv::Matx33d h = homography(corners, pattern.cells);
    double white = 0, black = 0;
    int whites = 0, blacks = 0;
    // The centres of the cells, and of the margin's beside the edges.
    for (int row = -1; row <= pattern.cells; ++row)
        for (int col = -1; col <= pattern.cells; ++col) {
            const bool margin = row < 0 || col < 0 || row == pattern.cells || col == pattern.cells;
            // Half a cell out may be beyond a narrow margin.
            const double x = std::clamp(col + 0.5, -0.3, pattern.cells + 0.3);
            const double y = std::clamp(row + 0.5, -0.3, pattern.cells + 0.3);
            const double z = h(2, 0) * x + h(2, 1) * y + h(2, 2);
            const int px = cvRound((h(0, 0) * x + h(0, 1) * y + h(0, 2)) / z);
            const int py = cvRound((h(1, 0) * x + h(1, 1) * y + h(1, 2)) / z);
            if (px < 0 || py < 0 || px >= gray.cols || py >= gray.rows) continue;
            const double v = gray.at<std::uint8_t>(py, px);
            if (margin || smeared(pattern, x, y, {}).value > 0.5) {
                white += v;
                ++whites;
            } else {
                black += v;
                ++blacks;
            }
        }
    return whites && blacks ? white / whites - black / blacks : 0;
}

std::optional<MarkerAlignment> alignMarker(const cv::Mat& gray, const MarkerPattern& pattern,
                                           const MarkerGuess& guess) {
    const double cells = pattern.cells;
    const cv::Matx22d toPixels = linearPart(guess.corners, cells);
    if (std::abs(cv::determinant(toPixels)) < 1 || !(guess.contrast > 5)) return std::nullopt;
    const cv::Matx22d toCells = toPixels.inv();
    const double cellPx = meanSide(guess.corners) / cells;
    const Point2 centre = middle(guess.corners);
    const Point2 moved = times(toCells, guess.moved), lastBlur = times(toCells, guess.blur);

    // How far from the expected place to look, in cells: a marker at rest may start to move,
    // and one that moves may turn back.
    const double reach = std::min(0.5 * cells + 0.6 * norm(moved), 2 * cells);

    // The part of the image that may matter, smoothed as the pattern is.
    const double around = (cells / 2 + reach + 2) * cellPx * 1.5;
    const cv::Rect roi = cv::Rect(cv::Point(cvFloor(centre.x - around), cvFloor(centre.y - around)),
                                  cv::Point(cvCeil(centre.x + around), cvCeil(centre.y + around))) &
                         cv::Rect(0, 0, gray.cols, gray.rows);
    if (roi.width < 8 || roi.height < 8) return std::nullopt;
    cv::Mat smooth;
    gray(roi).convertTo(smooth, CV_32F);
    cv::GaussianBlur(smooth, smooth, {}, std::max(0.5, kSmoothing * cellPx));
    const Point2 origin{static_cast<double>(roi.x), static_cast<double>(roi.y)};

    cv::Mat dx, dy, image;
    cv::Sobel(smooth, dx, CV_32F, 1, 0, 3, 1.0 / 8);
    cv::Sobel(smooth, dy, CV_32F, 0, 1, 3, 1.0 / 8);
    cv::merge(std::vector<cv::Mat>{smooth, dx, dy}, image);

    // The fit as an alignment, if it can be the marker.
    const auto accepted = [&](const Fit& fit) -> std::optional<MarkerAlignment> {
        if (fit.correlation < kMinCorrelation || fit.contrast < kMinContrast * guess.contrast ||
            fit.contrast > kMaxContrast * guess.contrast)
            return std::nullopt;
        const Point2 at = middle(fit.corners);
        const Point2 total = times(toCells, {at.x - centre.x + guess.moved.x, at.y - centre.y + guess.moved.y});
        if (norm(fit.blur) > longestBlur(total, moved)) return std::nullopt;
        const double grown = meanSide(fit.corners) / meanSide(guess.corners);
        if (grown < 0.75 || grown > 1.33) return std::nullopt;
        std::vector<cv::Point2f> outline;
        for (const Point2& p : fit.corners) {
            if (p.x < 0 || p.y < 0 || p.x > gray.cols - 1 || p.y > gray.rows - 1) return std::nullopt;
            outline.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
        }
        if (!cv::isContourConvex(outline)) return std::nullopt;
        return MarkerAlignment{fit.corners, times(linearPart(fit.corners, cells), fit.blur)};
    };

    // A marker that keeps moving is where it was heading, smeared as before.
    if (norm(lastBlur) > 0) {
        const auto fit = refineFit(image, origin, pattern, guess.corners, lastBlur, guess.contrast);
        if (fit && fit->correlation >= kGoodCorrelation)
            if (const auto alignment = accepted(*fit)) return alignment;
    }
    if (!guess.searchAround) return std::nullopt;

    // Coarse search. Turned upright, the image is compared with the pattern at every place, for
    // several smears: those of the known motion, and some in every direction for a new one.
    const int side = pattern.cells * kCoarsePerCell;
    const int extra = static_cast<int>(std::ceil(reach * kCoarsePerCell));
    const int size = side + 2 * extra;
    cv::Matx23d map;  // from upright pixels to pixels of `smooth`
    for (int r = 0; r < 2; ++r) {
        map(r, 0) = toPixels(r, 0) / kCoarsePerCell;
        map(r, 1) = toPixels(r, 1) / kCoarsePerCell;
        map(r, 2) = (r == 0 ? centre.x - origin.x : centre.y - origin.y) -
                    (map(r, 0) + map(r, 1)) * (size - 1) / 2.0;
    }
    cv::Mat upright;
    cv::warpAffine(smooth, upright, map, {size, size}, cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                   cv::BORDER_REPLICATE);
    std::vector<Point2> blurs = {{0, 0}, moved, {moved.x / 2, moved.y / 2}, lastBlur};
    for (const double length : {1.0, 2.0, 3.5})
        for (int k = 0; k < 4; ++k)
            blurs.push_back({length * std::cos(k * CV_PI / 4), length * std::sin(k * CV_PI / 4)});
    struct Start {
        double score;
        Point2 offset, blur;  // in cells
    };
    std::vector<Start> starts;
    for (const Point2& blur : blurs) {
        if (norm(blur) > cells) continue;
        cv::Mat wanted(side, side, CV_32F), scores;
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x)
                wanted.at<float>(y, x) = static_cast<float>(
                    smeared(pattern, (x + 0.5) / kCoarsePerCell, (y + 0.5) / kCoarsePerCell, blur).value);
        cv::matchTemplate(upright, wanted, scores, cv::TM_CCOEFF_NORMED);
        double best = 0;
        cv::Point at;
        cv::minMaxLoc(scores, nullptr, &best, nullptr, &at);
        const Point2 offset{static_cast<double>(at.x - extra) / kCoarsePerCell,
                            static_cast<double>(at.y - extra) / kCoarsePerCell};
        if (best > 0.4 && norm(blur) <= longestBlur({moved.x + offset.x, moved.y + offset.y}, moved))
            starts.push_back({best, offset, blur});
    }
    if (starts.empty()) return std::nullopt;
    std::stable_sort(starts.begin(), starts.end(),
                     [](const Start& a, const Start& b) { return a.score > b.score; });
    if (starts.size() > kStarts) starts.resize(kStarts);

    std::optional<Fit> best;
    for (const Start& s : starts) {
        const Point2 by = times(toPixels, s.offset);
        Quad from = guess.corners;
        for (Point2& p : from) p = {p.x + by.x, p.y + by.y};
        const auto fit = refineFit(image, origin, pattern, from, s.blur, guess.contrast);
        if (fit && (!best || fit->correlation > best->correlation)) best = fit;
        if (best && best->correlation >= kGoodCorrelation) break;
    }
    return best ? accepted(*best) : std::nullopt;
}

}  // namespace arucotrack
