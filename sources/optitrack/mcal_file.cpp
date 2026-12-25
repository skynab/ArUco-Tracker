// Reads the cameras' lens models from a Motive .mcal calibration file, described at
// https://docs.optitrack.com/motive/calibration/.mcal-xml-calibration-files
//
// The file is XML. Only the Camera elements and two of their children matter here, so a small
// reader of tags and attributes does, rather than a full XML library.

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <locale>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "optitrack_camera_model.h"

namespace arucotrack {
namespace {

struct Tag {
    std::string name;
    std::map<std::string, std::string> attributes;
    bool closing = false;      ///< </name>
    bool selfClosing = false;  ///< <name ... />
};

// The text of an attribute value with XML's character references replaced. Characters outside
// ASCII become '?': nothing read here needs them.
std::string decode(const std::string& raw) {
    static const std::map<std::string, char> named = {
        {"lt", '<'}, {"gt", '>'}, {"amp", '&'}, {"quot", '"'}, {"apos", '\''}};
    std::string out;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const std::size_t end = raw[i] == '&' ? raw.find(';', i) : std::string::npos;
        if (end == std::string::npos) {
            out += raw[i];
            continue;
        }
        const std::string entity = raw.substr(i + 1, end - i - 1);
        if (const auto it = named.find(entity); it != named.end()) {
            out += it->second;
        } else if (entity.size() > 1 && entity[0] == '#') {
            const bool hex = entity[1] == 'x' || entity[1] == 'X';
            const long code = std::strtol(entity.c_str() + (hex ? 2 : 1), nullptr, hex ? 16 : 10);
            out += code > 0 && code < 128 ? static_cast<char>(code) : '?';
        } else {
            throw std::runtime_error("unknown entity &" + entity + ";");
        }
        i = end;
    }
    return out;
}

bool isNameChar(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == ':' || c == '-' ||
           c == '.';
}

// The next tag from `pos` on, past text, comments, CDATA, declarations and processing
// instructions; nothing at the end of the text. Throws on malformed markup.
std::optional<Tag> nextTag(const std::string& text, std::size_t& pos) {
    const auto fail = [&](std::size_t at) {
        return std::runtime_error("malformed XML at byte " + std::to_string(at));
    };
    const auto skip = [&](std::size_t from, const char* end) {
        const std::size_t found = text.find(end, from);
        if (found == std::string::npos) throw fail(from);
        return found + std::char_traits<char>::length(end);
    };
    for (;;) {
        const std::size_t open = text.find('<', pos);
        if (open == std::string::npos) return std::nullopt;
        const std::string_view rest = std::string_view(text).substr(open);
        if (rest.rfind("<!--", 0) == 0) {
            pos = skip(open + 4, "-->");
        } else if (rest.rfind("<![CDATA[", 0) == 0) {
            pos = skip(open + 9, "]]>");
        } else if (rest.rfind("<?", 0) == 0) {
            pos = skip(open + 2, "?>");
        } else if (rest.rfind("<!", 0) == 0) {
            pos = skip(open + 2, ">");
        } else {
            break;
        }
    }

    Tag tag;
    std::size_t i = text.find('<', pos) + 1;
    if (i < text.size() && text[i] == '/') {
        tag.closing = true;
        ++i;
    }
    const std::size_t nameStart = i;
    while (i < text.size() && isNameChar(text[i])) ++i;
    tag.name = text.substr(nameStart, i - nameStart);
    if (tag.name.empty()) throw fail(nameStart);
    for (;;) {
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
        if (i >= text.size()) throw fail(i);
        if (text[i] == '>') {
            ++i;
            break;
        }
        if (text.compare(i, 2, "/>") == 0 && !tag.closing) {
            tag.selfClosing = true;
            i += 2;
            break;
        }
        if (tag.closing) throw fail(i);
        const std::size_t keyStart = i;
        while (i < text.size() && isNameChar(text[i])) ++i;
        const std::string key = text.substr(keyStart, i - keyStart);
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
        if (key.empty() || i >= text.size() || text[i] != '=') throw fail(i);
        ++i;
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
        if (i >= text.size() || (text[i] != '"' && text[i] != '\'')) throw fail(i);
        const std::size_t end = text.find(text[i], i + 1);
        if (end == std::string::npos) throw fail(i);
        tag.attributes[key] = decode(text.substr(i + 1, end - i - 1));
        i = end + 1;
    }
    pos = i;
    return tag;
}

// A number written in the file, whatever the program's locale.
double number(const Tag& tag, const std::string& key, const std::string& camera) {
    const auto it = tag.attributes.find(key);
    if (it == tag.attributes.end())
        throw std::runtime_error("camera " + camera + ": " + tag.name + " has no " + key);
    std::istringstream in(it->second);
    in.imbue(std::locale::classic());
    double value = 0;
    if (!(in >> value) || !(in >> std::ws).eof())
        throw std::runtime_error("camera " + camera + ": " + tag.name + " " + key +
                                 " is not a number: " + it->second);
    return value;
}

}  // namespace

std::vector<OptiTrackCamera> loadMcal(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read calibration file: " + path);
    std::ostringstream buffer;
    buffer << file.rdbuf();
    std::string text = buffer.str();
    if (text.rfind("\xEF\xBB\xBF", 0) == 0) text.erase(0, 3);  // UTF-8 byte order mark
    if (text.rfind("\xFF\xFE", 0) == 0 || text.rfind("\xFE\xFF", 0) == 0)
        throw std::runtime_error("calibration file " + path + " is UTF-16; save it as UTF-8");

    try {
        std::vector<OptiTrackCamera> cameras;
        std::vector<std::string> open;  // elements not yet closed, outermost first
        std::optional<OptiTrackCamera> camera;
        bool haveIntrinsics = false;
        const auto finishCamera = [&] {
            if (!haveIntrinsics)
                throw std::runtime_error("camera " + camera->serial +
                                         " has no IntrinsicStandardCameraModel");
            cameras.push_back(*camera);
            camera.reset();
        };

        std::size_t pos = 0;
        while (const auto tag = nextTag(text, pos)) {
            if (tag->closing) {
                if (open.empty() || open.back() != tag->name)
                    throw std::runtime_error("unexpected </" + tag->name + ">");
                open.pop_back();
                if (tag->name == "Camera") finishCamera();
                continue;
            }
            if (tag->name == "Camera") {
                if (camera) throw std::runtime_error("a Camera inside a Camera");
                const auto serial = tag->attributes.find("Serial");
                camera = OptiTrackCamera{};
                camera->serial = serial == tag->attributes.end() ? "" : serial->second;
                haveIntrinsics = false;
            } else if (camera && tag->name == "IntrinsicStandardCameraModel") {
                const std::string& s = camera->serial;
                OptiTrackIntrinsics& i = camera->intrinsics;
                i.lensCenterX = number(*tag, "LensCenterX", s);
                i.lensCenterY = number(*tag, "LensCenterY", s);
                i.horizontalFocalLength = number(*tag, "HorizontalFocalLength", s);
                i.verticalFocalLength = number(*tag, "VerticalFocalLength", s);
                i.k1 = number(*tag, "k1", s);
                i.k2 = number(*tag, "k2", s);
                i.k3 = number(*tag, "k3", s);
                i.tangentialX = number(*tag, "TangentialX", s);
                i.tangentialY = number(*tag, "TangentialY", s);
                haveIntrinsics = true;
            } else if (camera && tag->name == "Attributes") {
                if (tag->attributes.count("ImagerPixelWidth"))
                    camera->width = static_cast<int>(number(*tag, "ImagerPixelWidth", camera->serial));
                if (tag->attributes.count("ImagerPixelHeight"))
                    camera->height = static_cast<int>(number(*tag, "ImagerPixelHeight", camera->serial));
            }
            if (!tag->selfClosing)
                open.push_back(tag->name);
            else if (tag->name == "Camera")
                finishCamera();
        }
        if (!open.empty()) throw std::runtime_error("<" + open.back() + "> is never closed");
        if (cameras.empty()) throw std::runtime_error("no cameras");
        return cameras;
    } catch (const std::runtime_error& e) {
        throw std::runtime_error("calibration file " + path + ": " + e.what());
    }
}

}  // namespace arucotrack
