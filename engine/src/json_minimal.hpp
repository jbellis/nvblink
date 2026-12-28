#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace nvb {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue, std::less<>>;

struct JsonValue {
    using Variant = std::variant<std::nullptr_t, bool, int64_t, double, std::string, JsonArray, JsonObject>;
    Variant v{nullptr};

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool() const { return std::holds_alternative<bool>(v); }
    bool is_int() const { return std::holds_alternative<int64_t>(v); }
    bool is_double() const { return std::holds_alternative<double>(v); }
    bool is_number() const { return is_int() || is_double(); }
    bool is_string() const { return std::holds_alternative<std::string>(v); }
    bool is_array() const { return std::holds_alternative<JsonArray>(v); }
    bool is_object() const { return std::holds_alternative<JsonObject>(v); }

    bool as_bool() const { return std::get<bool>(v); }
    int64_t as_int() const {
        if (is_int()) return std::get<int64_t>(v);
        if (is_double()) return static_cast<int64_t>(std::get<double>(v));
        throw std::runtime_error("JsonValue: not an integer");
    }
    double as_double() const {
        if (is_double()) return std::get<double>(v);
        if (is_int()) return static_cast<double>(std::get<int64_t>(v));
        throw std::runtime_error("JsonValue: not a number");
    }
    const std::string& as_string() const { return std::get<std::string>(v); }
    const JsonArray& as_array() const { return std::get<JsonArray>(v); }
    const JsonObject& as_object() const { return std::get<JsonObject>(v); }

    bool contains(std::string_view key) const {
        if (!is_object()) return false;
        const auto& obj = as_object();
        return obj.find(key) != obj.end();
    }
    const JsonValue& at(std::string_view key) const {
        const auto& obj = as_object();
        auto it = obj.find(key);
        if (it == obj.end()) {
            throw std::runtime_error(std::string("JsonValue missing key: ") + std::string(key));
        }
        return it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : s_(src) {}

    JsonValue parse() {
        skip_ws();
        JsonValue val = parse_value();
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::runtime_error("JsonParser: trailing characters");
        }
        return val;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) throw std::runtime_error("JsonParser: unexpected EOF");
        return s_[pos_];
    }

    char get() {
        char c = peek();
        ++pos_;
        return c;
    }

    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return JsonValue{parse_string()};
        if (c == 't') { expect("true"); return JsonValue{true}; }
        if (c == 'f') { expect("false"); return JsonValue{false}; }
        if (c == 'n') { expect("null"); return JsonValue{nullptr}; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("JsonParser: unexpected char ") + c);
    }

    void expect(std::string_view lit) {
        if (s_.substr(pos_, lit.size()) != lit) {
            throw std::runtime_error(std::string("JsonParser: expected ") + std::string(lit));
        }
        pos_ += lit.size();
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("JsonParser: expected '\"'");
        std::string out;
        while (true) {
            char c = get();
            if (c == '"') break;
            if (c == '\\') {
                char e = get();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) throw std::runtime_error("JsonParser: short \\u escape");
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else throw std::runtime_error("JsonParser: bad hex in \\u");
                        }
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: throw std::runtime_error("JsonParser: unknown escape");
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

    JsonValue parse_number() {
        size_t start = pos_;
        bool is_float = false;
        auto digits = [&] {
            size_t first = pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            if (first == pos_) throw std::runtime_error("JsonParser: missing digit");
        };
        if (s_[pos_] == '-') ++pos_;
        if (peek() == '0') ++pos_;
        else digits();
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            digits();
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            digits();
        }
        std::string tmp(s_.substr(start, pos_ - start));
        if (is_float) {
            return JsonValue{std::strtod(tmp.c_str(), nullptr)};
        }
        return JsonValue{static_cast<int64_t>(std::strtoll(tmp.c_str(), nullptr, 10))};
    }

    JsonValue parse_array() {
        get(); // '['
        JsonArray arr;
        skip_ws();
        if (peek() == ']') { get(); return JsonValue{std::move(arr)}; }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("JsonParser: expected ',' or ']'");
        }
        return JsonValue{std::move(arr)};
    }

    JsonValue parse_object() {
        get(); // '{'
        JsonObject obj;
        skip_ws();
        if (peek() == '}') { get(); return JsonValue{std::move(obj)}; }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') throw std::runtime_error("JsonParser: expected ':'");
            JsonValue val = parse_value();
            if (!obj.emplace(std::move(key), std::move(val)).second)
                throw std::runtime_error("JsonParser: duplicate key");
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("JsonParser: expected ',' or '}'");
        }
        return JsonValue{std::move(obj)};
    }
};

inline JsonValue parse_json(std::string_view src) {
    return JsonParser(src).parse();
}

} // namespace nvb
