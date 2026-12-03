import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        y = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * y


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.cat([avg_out, max_out], dim=1)
        attention = self.conv(attention)
        return x * self.sigmoid(attention)


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


class MultiScaleFeatureExtractor(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.conv5x5 = nn.Sequential(
            nn.Conv2d(channels, channels, 5, padding=2, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.raw_rf_gaps = nn.Parameter(torch.tensor([-1.5, -1.5]))
        self.fusion = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def _monotonic_weights(self):
        gaps = F.softplus(self.raw_rf_gaps)
        gap_alpha_beta = gaps[0]
        gap_beta_gamma = gaps[1]
        score_gamma = torch.zeros_like(gap_alpha_beta)
        score_beta = gap_beta_gamma
        score_alpha = gap_alpha_beta + gap_beta_gamma
        scores = torch.stack([score_alpha, score_beta, score_gamma], dim=0)
        return F.softmax(scores, dim=0)

    def forward(self, x):
        f1 = self.conv1x1(x)
        f3 = self.conv3x3(x)
        f5 = self.conv5x5(x)
        weights = self._monotonic_weights()
        alpha = weights[0].view(1, 1, 1, 1)
        beta = weights[1].view(1, 1, 1, 1)
        gamma = weights[2].view(1, 1, 1, 1)
        multi_scale = alpha * f5 + beta * f3 + gamma * f1
        return self.fusion(multi_scale)


class EdgeEnhancementModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.horizontal_conv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.vertical_conv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.diagonal_conv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.edge_fusion = nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self._init_sobel_weights()

    def _init_sobel_weights(self):
        sobel_h = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        sobel_v = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]])
        sobel_d = torch.tensor([[0., 1., 2.], [-1., 0., 1.], [-2., -1., 0.]])
        for conv, weight in zip([self.horizontal_conv, self.vertical_conv, self.diagonal_conv],
                                [sobel_h, sobel_v, sobel_d]):
            with torch.no_grad():
                weight_tensor = weight.unsqueeze(0).unsqueeze(0)
                for i in range(conv.out_channels):
                    conv.weight[i] = weight_tensor

    def forward(self, x):
        h_edge = self.horizontal_conv(x)
        v_edge = self.vertical_conv(x)
        d_edge = self.diagonal_conv(x)
        edges = torch.cat([h_edge, v_edge, d_edge], dim=1)
        edges = self.edge_fusion(edges)
        edges = self.bn(edges)
        return edges


class PreliminaryEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.fusion = nn.Conv2d(channels * 3, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)
        dense = torch.cat([f1, f2, f3], dim=1)
        out = self.fusion(dense)
        out = self.bn(out)
        return out + x


class ContextConditionedEdgeGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, gate_input):
        return self.gate_net(gate_input)


class LowFrequencyEdgeSelectionHead(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.preliminary_encoder = PreliminaryEncoder(channels)

        self.low_freq_process = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.raw_low_freq_scale = nn.Parameter(torch.tensor(-0.43275213))

        self.multi_scale = MultiScaleFeatureExtractor(channels)
        self.cbam = CBAM(channels, reduction=16, kernel_size=7)

        self.edge_enhance = EdgeEnhancementModule(channels)
        self.edge_projection = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.edge_gate = ContextConditionedEdgeGate(channels)
        self.raw_edge_scale = nn.Parameter(torch.tensor(-1.1))

        self.output_projection = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        encoded = self.preliminary_encoder(x)

        h, w = encoded.shape[-2:]
        pad_h, pad_w = h % 2, w % 2
        padded = F.pad(encoded, (0, pad_w, 0, pad_h), mode='replicate') if (pad_h or pad_w) else encoded
        low_context = F.avg_pool2d(padded, kernel_size=2, stride=2)
        low_context = self.low_freq_process(low_context)
        low_context = F.interpolate(
            low_context, size=padded.shape[-2:], mode='bilinear', align_corners=False
        )
        low_context = low_context[..., :h, :w]
        low_freq_scale = F.softplus(self.raw_low_freq_scale)
        biased = encoded + low_freq_scale * low_context
        multi_scale_feat = self.multi_scale(biased)
        attended_context = self.cbam(multi_scale_feat)
        context_feat = multi_scale_feat + attended_context

        edge_raw = self.edge_enhance(encoded)
        edge_feat = self.edge_projection(edge_raw)

        gate_input = torch.cat([context_feat, edge_feat], dim=1)
        edge_gate = self.edge_gate(gate_input)
        gated_edge = edge_gate * edge_feat

        edge_scale = torch.sigmoid(self.raw_edge_scale)
        refined = context_feat + edge_scale * gated_edge

        out = self.output_projection(refined) + encoded
        return out


class AdaptiveFusionGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.weight_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels * 2, 1),
        )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, original_feat, refined_feat):
        concat = torch.cat([original_feat, refined_feat], dim=1)
        logits = self.weight_net(concat)
        b = logits.shape[0]
        logits = logits.view(b, 2, self.channels, 1, 1)
        weights = torch.softmax(logits, dim=1)
        w_original = weights[:, 0]
        w_refined = weights[:, 1]
        weighted_original = original_feat * w_original
        weighted_refined = refined_feat * w_refined
        weighted_concat = torch.cat([weighted_original, weighted_refined], dim=1)
        return self.fusion_conv(weighted_concat)


class AdaptiveComplementaryFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.adaptive_gate = AdaptiveFusionGate(channels)

    def forward(self, data):
        original_feat, refined_feat = data
        return self.adaptive_gate(original_feat, refined_feat)
